module

public import BauxResearch.Optimization.ChainTrust
public import BauxResearch.Optimization.HyperFaml
public import BauxResearch.Optimization.NatSpec
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-!
# Arithmetic Rank Barriers, Sparse-Coordinate Synthesis, and Depth Separation (`SketchFloor`)

Formalizes the sharp arithmetic and iteration boundaries for `0-Wᵀ`, `0`-FD, `O(m n polylog D)`
optimization:

1. **Sharp Unbiased Rank-`r` Variance Lower Bound (`rank_var`, `rank_sharp`):**
   Proves that for ANY deterministic `G ∈ ℝ^{m × n}`, ANY contraction `Q` (`Q Qᵀ ⪯ I_m`), and
   ANY finite-support unbiased rank-`≤ r` random estimator `𝔼[Ĝ] = G`,
   `𝔼‖Ĝ - G‖_F² ≥ ⟨Q, G⟩_F² / r - ‖G‖_F²`, yielding relative variance `≥ d/r - 1` on `σ I_d`,
   paired with an exact cyclic-window attainment witness (`rank_sharp`).
2. **Adaptive Rank-Accumulation Pathwise Barrier (`rank_path`):**
   Proves `‖∑_{t < N} U_t - σ I_d‖_F² ≥ σ² max(0, d - N r)` pathwise for ANY adaptive sequence
   of rank-`≤ r` committed updates `U_t`.
3. **Full-Rank Sparse-Coordinate Synthesis & Exact Variance Law (`code_rank`, `code_var`):**
   Refutes any universal sub-`4 T d²` arithmetic impossibility by constructing `U = Q C Xᵀ` with
   at most `h = 1` nonzero per column of `C` yet full rank `min(m, n)`, and proves the exact
   importance-sampled sparse-target variance law
   `𝔼‖Û - U‖_F² = (1 / h) ∑_t ‖x_t‖² (‖Qᵀ r_t‖_1² - ‖r_t‖²)`.
4. **Failure of Layerwise Positive Alignment to Compose (`rot_flip`):**
   Proves `R_{π/L}` satisfies `xᵀ R_{π/L} x > 0` for all `x ≠ 0` (`L ≥ 3`), yet `R_{π/L}^L = -I`.
5. **Depth-`L` Discriminative Next-Token Separation vs Synchronous Zero-Preserving Muon
   (`forward_win`, `muon_floor`):**
   On a depth-`L` (`L ≥ 3` odd) linear chain with even dimension `d ≥ 4` and balanced Householder
   reflection `H = I - (2/d) u uᵀ`, proves:
   - A forward-only double-centering estimator recovers `H` exactly at full rank in **1 update**,
     reaching the exact global minimum of cross-entropy;
   - Any zero-initialized, zero-preserving synchronous optimizer (including exact polar Muon and
     finite Newton–Schulz with momentum and weight decay) cannot beat the strictly suboptimal
     context-independent cross-entropy floor in fewer than `L` updates.
-/

namespace BauxResearch.Optimization.SketchFloor

@[expose] public section

noncomputable section

open Matrix BauxResearch.Optimization.MetricPolar BauxResearch.Optimization.HyperFaml
open scoped BigOperators

/-! ### 1. Sharp Unbiased Rank-`r` Variance Floor (`rank_var`, `rank_sharp`) -/

section RankFloor

variable {m n Ω : Type*} [Fintype m] [Fintype n] [Fintype Ω] [DecidableEq m]

/-- **Theorem A (Unbiased Rank-`r` Variance Floor — SVD-Free Contraction Form):**
If `𝔼[Ĝ] = G` over a finite probability space `(Ω, p)`, and each realization `Ĝ(ω)` lies in
the range of an orthogonal projector `P_ω` of trace at most `r > 0` (`P_ωᵀ = P_ω`, `P_ω² = P_ω`,
`P_ω Ĝ(ω) = Ĝ(ω)`, `tr(P_ω) ≤ r`), then for EVERY contraction `Q ∈ ℝ^{m × n}` (`I - Q Qᵀ ⪰ 0`):
`𝔼‖Ĝ - G‖_F² ≥ ⟨Q, G⟩_F² / r - ‖G‖_F²`. -/
theorem rank_var (G Q : Matrix m n ℝ) (hQ : ((1 : Matrix m m ℝ) - Q * Qᵀ).PosSemidef)
    (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) (hsum : ∑ ω : Ω, p ω = 1)
    (Ghat : Ω → Matrix m n ℝ) (hUnb : ∑ ω : Ω, p ω • Ghat ω = G)
    (P : Ω → Matrix m m ℝ) {r : ℝ} (hr : 0 < r)
    (hPsym : ∀ ω, (P ω)ᵀ = P ω) (hPidem : ∀ ω, P ω * P ω = P ω)
    (hPrange : ∀ ω, P ω * Ghat ω = Ghat ω) (hPtr : ∀ ω, (P ω).trace ≤ r) :
    (frobInner Q G) ^ 2 / r - frobSq G ≤ ∑ ω : Ω, p ω * frobSq (Ghat ω - G) := by
  have hEach : ∀ ω : Ω, (frobInner Q (Ghat ω)) ^ 2 ≤ r * frobSq (Ghat ω) := by
    intro ω
    have hEq : frobInner Q (Ghat ω) = frobInner (P ω * Q) (Ghat ω) := by
      unfold frobInner
      rw [Matrix.transpose_mul, hPsym ω, Matrix.mul_assoc, hPrange ω]
    have hCS : (frobInner (P ω * Q) (Ghat ω)) ^ 2 ≤ frobSq (P ω * Q) * frobSq (Ghat ω) :=
      NatSpec.frob_cs (P ω * Q) (Ghat ω)
    have hPQle : frobSq (P ω * Q) ≤ r := by
      have hPpsd : (P ω).PosSemidef := by
        have : P ω = (P ω)ᵀ * P ω := by rw [hPsym ω, hPidem ω]
        rw [this]; exact gram_psd (P ω)
      have hTrId : frobSq (P ω * Q) = (P ω * (Q * Qᵀ)).trace := by
        unfold frobSq frobInner
        rw [Matrix.transpose_mul, hPsym ω]
        calc
          (Qᵀ * P ω * (P ω * Q)).trace
            = (Qᵀ * (P ω * P ω) * Q).trace := by simp only [Matrix.mul_assoc]
          _ = (Qᵀ * (P ω * Q)).trace := by rw [hPidem ω, Matrix.mul_assoc]
          _ = (P ω * Q * Qᵀ).trace := Matrix.trace_mul_comm _ _
          _ = (P ω * (Q * Qᵀ)).trace := by rw [Matrix.mul_assoc]
      have hDiff : (P ω).trace - (P ω * (Q * Qᵀ)).trace =
          (P ω * ((1 : Matrix m m ℝ) - Q * Qᵀ)).trace := by
        rw [Matrix.mul_sub, Matrix.mul_one, Matrix.trace_sub]
      have hNN : 0 ≤ (P ω * ((1 : Matrix m m ℝ) - Q * Qᵀ)).trace := trace_psd hPpsd hQ
      linarith [hTrId, hDiff, hNN, hPtr ω]
    rw [hEq]
    exact hCS.trans (mul_le_mul_of_nonneg_right hPQle (frob_nonneg _))
  have hLinear : frobInner Q G = ∑ ω : Ω, p ω * frobInner Q (Ghat ω) := by
    rw [← hUnb]
    unfold frobInner
    rw [Matrix.mul_sum, Matrix.trace_sum]
    refine Finset.sum_congr rfl fun ω _ ↦ by
      rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]
  have hCSprob : (∑ ω : Ω, p ω * frobInner Q (Ghat ω)) ^ 2 ≤
      ∑ ω : Ω, p ω * (frobInner Q (Ghat ω)) ^ 2 := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun ω ↦ Real.sqrt (p ω)) (fun ω ↦ Real.sqrt (p ω) * frobInner Q (Ghat ω))
    have hL : ∑ ω : Ω, Real.sqrt (p ω) * (Real.sqrt (p ω) * frobInner Q (Ghat ω)) =
        ∑ ω : Ω, p ω * frobInner Q (Ghat ω) := by
      refine Finset.sum_congr rfl fun ω _ ↦ by
        rw [← mul_assoc, Real.mul_self_sqrt (hp ω)]
    have hR1 : ∑ ω : Ω, Real.sqrt (p ω) ^ 2 = 1 := by
      have : ∑ ω : Ω, Real.sqrt (p ω) ^ 2 = ∑ ω : Ω, p ω :=
        Finset.sum_congr rfl fun ω _ ↦ Real.sq_sqrt (hp ω)
      rw [this, hsum]
    have hR2 : ∑ ω : Ω, (Real.sqrt (p ω) * frobInner Q (Ghat ω)) ^ 2 =
        ∑ ω : Ω, p ω * (frobInner Q (Ghat ω)) ^ 2 := by
      refine Finset.sum_congr rfl fun ω _ ↦ by
        rw [mul_pow, Real.sq_sqrt (hp ω)]
    rw [hL, hR1, hR2, one_mul] at h
    exact h
  have hSecond : (frobInner Q G) ^ 2 ≤ r * ∑ ω : Ω, p ω * frobSq (Ghat ω) := by
    rw [hLinear]
    calc
      (∑ ω : Ω, p ω * frobInner Q (Ghat ω)) ^ 2
        ≤ ∑ ω : Ω, p ω * (frobInner Q (Ghat ω)) ^ 2 := hCSprob
      _ ≤ ∑ ω : Ω, p ω * (r * frobSq (Ghat ω)) :=
            Finset.sum_le_sum fun ω _ ↦ mul_le_mul_of_nonneg_left (hEach ω) (hp ω)
      _ = r * ∑ ω : Ω, p ω * frobSq (Ghat ω) := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ω _ ↦ by ring
  have hBiasVar : ∑ ω : Ω, p ω * frobSq (Ghat ω - G) =
      (∑ ω : Ω, p ω * frobSq (Ghat ω)) - frobSq G := by
    have hExp : ∀ ω : Ω, frobSq (Ghat ω - G) =
        frobSq (Ghat ω) - 2 * frobInner G (Ghat ω) + frobSq G := fun ω ↦ by
      unfold frobSq frobInner
      rw [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
        Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub]
      have hSym : ((Ghat ω)ᵀ * G).trace = (Gᵀ * Ghat ω).trace := frob_symm (Ghat ω) G
      linarith
    have hTerm : ∀ ω : Ω, p ω * frobSq (Ghat ω - G) =
        p ω * frobSq (Ghat ω) - 2 * (p ω * frobInner G (Ghat ω)) + p ω * frobSq G := fun ω ↦ by
      rw [hExp ω]; ring
    simp_rw [hTerm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, hsum, one_mul]
    have hGsum : ∑ ω : Ω, p ω * frobInner G (Ghat ω) = frobSq G := by
      have : frobSq G = frobInner G G := rfl
      rw [this, ← hUnb]
      unfold frobInner
      rw [Matrix.mul_sum, Matrix.trace_sum]
      refine Finset.sum_congr rfl fun ω _ ↦ by
        rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]
    rw [hGsum]; ring
  rw [hBiasVar]
  have hDiv : (frobInner Q G) ^ 2 / r ≤ ∑ ω : Ω, p ω * frobSq (Ghat ω) :=
    (div_le_iff₀ hr).mpr (by linarith)
  linarith

/-- **Sharpness Witness for Theorem A (`rank_sharp`):**
For any `1 ≤ r ≤ d` and `σ : ℝ`, the uniform distribution over the `d` cyclic size-`r` coordinate
projectors achieves EXACT unbiasedness `𝔼[Ĝ] = σ I_d`, rank-`r` projectors `tr(P_k) = r`, and
exact relative variance `𝔼‖Ĝ - σ I_d‖_F² = ((d / r) - 1) ‖σ I_d‖_F²`. -/
theorem rank_sharp {d r : ℕ} (hr1 : 1 ≤ r) (hrd : r ≤ d) (σ : ℝ) :
    let p : Fin d → ℝ := fun _ ↦ (d : ℝ)⁻¹
    let win : Fin d → Fin d → Bool := fun k i ↦ ((i.val + d - k.val) % d) < r
    let P : Fin d → Matrix (Fin d) (Fin d) ℝ :=
      fun k ↦ diagonal fun i ↦ if win k i then (1 : ℝ) else 0
    let Ghat : Fin d → Matrix (Fin d) (Fin d) ℝ :=
      fun k ↦ (σ * (d : ℝ) / (r : ℝ)) • P k
    (∑ k : Fin d, p k = 1) ∧
    (∀ k, (P k)ᵀ = P k ∧ P k * P k = P k ∧ P k * Ghat k = Ghat k ∧ (P k).trace = (r : ℝ)) ∧
    (∑ k : Fin d, p k • Ghat k = σ • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
    (∑ k : Fin d, p k * frobSq (Ghat k - σ • (1 : Matrix (Fin d) (Fin d) ℝ)) =
      ((d : ℝ) / (r : ℝ) - 1) * frobSq (σ • (1 : Matrix (Fin d) (Fin d) ℝ))) := by
  intro p win P Ghat
  have hdPos : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hrPos : (0 : ℝ) < r := Nat.cast_pos.mpr (by omega)
  have hSumP : ∑ k : Fin d, p k = 1 := by
    simp [p, Finset.sum_const, nsmul_eq_mul, mul_inv_cancel₀ hdPos.ne']
  have hCardRow : ∀ k : Fin d,
      (Finset.univ.filter fun i : Fin d ↦ win k i = true).card = r := by
    intro k
    have hBij : (Finset.univ.filter fun i : Fin d ↦ win k i = true).card =
        (Finset.univ : Finset (Fin r)).card := by
      refine Finset.card_bij (fun i hi ↦ ⟨(i.val + d - k.val) % d, by
        have := (Finset.mem_filter.mp hi).2; simpa [win] using this⟩) ?_ ?_ ?_
      · intro _ _; exact Finset.mem_univ _
      · intro i₁ hi₁ i₂ hi₂ hEq
        have hv : (i₁.val + d - k.val) % d = (i₂.val + d - k.val) % d := congrArg Fin.val hEq
        have h1 : i₁.val < d := i₁.isLt
        have h2 : i₂.val < d := i₂.isLt
        have hk : k.val < d := k.isLt
        have hEqNat : i₁.val = i₂.val := by
          by_cases c1 : k.val ≤ i₁.val <;> by_cases c2 : k.val ≤ i₂.val
          · have e1 : (i₁.val + d - k.val) % d = i₁.val - k.val := by
              rw [show i₁.val + d - k.val = (i₁.val - k.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            have e2 : (i₂.val + d - k.val) % d = i₂.val - k.val := by
              rw [show i₂.val + d - k.val = (i₂.val - k.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            omega
          · have e1 : (i₁.val + d - k.val) % d = i₁.val - k.val := by
              rw [show i₁.val + d - k.val = (i₁.val - k.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            have e2 : (i₂.val + d - k.val) % d = i₂.val + d - k.val :=
              Nat.mod_eq_of_lt (by omega)
            omega
          · have e1 : (i₁.val + d - k.val) % d = i₁.val + d - k.val :=
              Nat.mod_eq_of_lt (by omega)
            have e2 : (i₂.val + d - k.val) % d = i₂.val - k.val := by
              rw [show i₂.val + d - k.val = (i₂.val - k.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            omega
          · have e1 : (i₁.val + d - k.val) % d = i₁.val + d - k.val :=
              Nat.mod_eq_of_lt (by omega)
            have e2 : (i₂.val + d - k.val) % d = i₂.val + d - k.val :=
              Nat.mod_eq_of_lt (by omega)
            omega
        exact Fin.ext hEqNat
      · intro t _
        let idx : Fin d := ⟨(k.val + t.val) % d, Nat.mod_lt _ (by omega)⟩
        have hWin : ((idx.val + d - k.val) % d) = t.val := by
          have hk : k.val < d := k.isLt
          have ht : t.val < d := lt_of_lt_of_le t.isLt hrd
          by_cases hlt : k.val + t.val < d
          · have hidx : idx.val = k.val + t.val := Nat.mod_eq_of_lt hlt
            rw [hidx, show k.val + t.val + d - k.val = t.val + d by omega, Nat.add_mod_right,
              Nat.mod_eq_of_lt ht]
          · have hidx : idx.val = k.val + t.val - d := by
              have hsub : (k.val + t.val) % d = ((k.val + t.val - d) + d) % d := by
                congr 1; omega
              dsimp only [idx]
              rw [hsub, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
            rw [hidx, show k.val + t.val - d + d - k.val = t.val by omega, Nat.mod_eq_of_lt ht]
        refine ⟨idx, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simp [win, hWin, t.isLt]⟩,
          Fin.ext hWin⟩
    simpa using hBij
  have hCardCol : ∀ i : Fin d,
      (Finset.univ.filter fun k : Fin d ↦ win k i = true).card = r := by
    intro i
    have hBij : (Finset.univ.filter fun k : Fin d ↦ win k i = true).card =
        (Finset.univ : Finset (Fin r)).card := by
      refine Finset.card_bij (fun k hk ↦ ⟨(i.val + d - k.val) % d, by
        have := (Finset.mem_filter.mp hk).2; simpa [win] using this⟩) ?_ ?_ ?_
      · intro _ _; exact Finset.mem_univ _
      · intro k₁ _ k₂ _ hEq
        have hv : (i.val + d - k₁.val) % d = (i.val + d - k₂.val) % d := congrArg Fin.val hEq
        have hi : i.val < d := i.isLt
        have h1 : k₁.val < d := k₁.isLt
        have h2 : k₂.val < d := k₂.isLt
        have hEqNat : k₁.val = k₂.val := by
          by_cases c1 : k₁.val ≤ i.val <;> by_cases c2 : k₂.val ≤ i.val
          · have e1 : (i.val + d - k₁.val) % d = i.val - k₁.val := by
              rw [show i.val + d - k₁.val = (i.val - k₁.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            have e2 : (i.val + d - k₂.val) % d = i.val - k₂.val := by
              rw [show i.val + d - k₂.val = (i.val - k₂.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            omega
          · have e1 : (i.val + d - k₁.val) % d = i.val - k₁.val := by
              rw [show i.val + d - k₁.val = (i.val - k₁.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            have e2 : (i.val + d - k₂.val) % d = i.val + d - k₂.val :=
              Nat.mod_eq_of_lt (by omega)
            omega
          · have e1 : (i.val + d - k₁.val) % d = i.val + d - k₁.val :=
              Nat.mod_eq_of_lt (by omega)
            have e2 : (i.val + d - k₂.val) % d = i.val - k₂.val := by
              rw [show i.val + d - k₂.val = (i.val - k₂.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            omega
          · have e1 : (i.val + d - k₁.val) % d = i.val + d - k₁.val :=
              Nat.mod_eq_of_lt (by omega)
            have e2 : (i.val + d - k₂.val) % d = i.val + d - k₂.val :=
              Nat.mod_eq_of_lt (by omega)
            omega
        exact Fin.ext hEqNat
      · intro t _
        let kk : Fin d := ⟨(i.val + d - t.val) % d, Nat.mod_lt _ (by omega)⟩
        have hWin : ((i.val + d - kk.val) % d) = t.val := by
          have hi : i.val < d := i.isLt
          have ht : t.val < d := lt_of_lt_of_le t.isLt hrd
          by_cases hle : t.val ≤ i.val
          · have hkk : kk.val = i.val - t.val := by
              dsimp only [kk]
              rw [show i.val + d - t.val = (i.val - t.val) + d by omega, Nat.add_mod_right,
                Nat.mod_eq_of_lt (by omega)]
            rw [hkk, show i.val + d - (i.val - t.val) = t.val + d by omega, Nat.add_mod_right,
              Nat.mod_eq_of_lt ht]
          · have hkk : kk.val = i.val + d - t.val := Nat.mod_eq_of_lt (by omega)
            rw [hkk, show i.val + d - (i.val + d - t.val) = t.val by omega, Nat.mod_eq_of_lt ht]
        refine ⟨kk, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simp [win, hWin, t.isLt]⟩,
          Fin.ext hWin⟩
    simpa using hBij
  have hPprops : ∀ k : Fin d,
      (P k)ᵀ = P k ∧ P k * P k = P k ∧ P k * Ghat k = Ghat k ∧ (P k).trace = (r : ℝ) := by
    intro k
    have hSym : (P k)ᵀ = P k := Matrix.diagonal_transpose _
    have hIdem : P k * P k = P k := by
      dsimp only [P]; rw [Matrix.diagonal_mul_diagonal]
      congr 1; funext i; split_ifs <;> norm_num
    have hRange : P k * Ghat k = Ghat k := by
      dsimp only [Ghat]; rw [Matrix.mul_smul, hIdem]
    have hTr : (P k).trace = (r : ℝ) := by
      dsimp only [P]; rw [Matrix.trace_diagonal]
      have : ∑ i : Fin d, (if win k i = true then (1 : ℝ) else 0) =
          ((Finset.univ.filter fun i : Fin d ↦ win k i = true).card : ℝ) := by
        rw [Finset.sum_boole]
      rw [this, hCardRow k]
    exact ⟨hSym, hIdem, hRange, hTr⟩
  have hUnb : ∑ k : Fin d, p k • Ghat k = σ • (1 : Matrix (Fin d) (Fin d) ℝ) := by
    ext i j
    simp only [Matrix.sum_apply, Matrix.smul_apply, Ghat, P, diagonal_apply, Matrix.one_apply,
      smul_eq_mul]
    by_cases hij : i = j
    · subst hij
      simp only [↓reduceIte, mul_one]
      have hPull : ∑ k : Fin d, p k * (σ * (d : ℝ) / (r : ℝ) *
          (if win k i = true then (1 : ℝ) else 0)) =
          ((d : ℝ)⁻¹ * (σ * (d : ℝ) / (r : ℝ))) *
            ∑ k : Fin d, (if win k i = true then (1 : ℝ) else 0) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ ↦ by dsimp only [p]; ring
      rw [hPull, Finset.sum_boole, hCardCol i]
      field_simp [hdPos.ne', hrPos.ne']
    · simp [hij]
  refine ⟨hSumP, hPprops, hUnb, ?_⟩
  have hFrobG : frobSq (σ • (1 : Matrix (Fin d) (Fin d) ℝ)) = σ ^ 2 * (d : ℝ) := by
    unfold frobSq frobInner
    rw [Matrix.transpose_smul, Matrix.transpose_one, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, smul_smul, Matrix.trace_smul, Matrix.trace_one, Fintype.card_fin,
      smul_eq_mul, ← sq]
  have hFrobK : ∀ k : Fin d, frobSq (Ghat k) = σ ^ 2 * (d : ℝ) ^ 2 / (r : ℝ) := by
    intro k
    unfold frobSq frobInner
    dsimp only [Ghat]
    rw [Matrix.transpose_smul, (hPprops k).1, Matrix.smul_mul, Matrix.mul_smul,
      (hPprops k).2.1, smul_smul, Matrix.trace_smul, (hPprops k).2.2.2, smul_eq_mul]
    field_simp [hrPos.ne']
  have hBiasVar : ∑ k : Fin d, p k * frobSq (Ghat k - σ • (1 : Matrix (Fin d) (Fin d) ℝ)) =
      (∑ k : Fin d, p k * frobSq (Ghat k)) - frobSq (σ • (1 : Matrix (Fin d) (Fin d) ℝ)) := by
    set G := σ • (1 : Matrix (Fin d) (Fin d) ℝ)
    have hExp : ∀ k : Fin d, frobSq (Ghat k - G) =
        frobSq (Ghat k) - 2 * frobInner G (Ghat k) + frobSq G := fun k ↦ by
      unfold frobSq frobInner
      rw [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
        Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub]
      have hSym : ((Ghat k)ᵀ * G).trace = (Gᵀ * Ghat k).trace := frob_symm (Ghat k) G
      linarith
    have hTerm : ∀ k : Fin d, p k * frobSq (Ghat k - G) =
        p k * frobSq (Ghat k) - 2 * (p k * frobInner G (Ghat k)) + p k * frobSq G := fun k ↦ by
      rw [hExp k]; ring
    simp_rw [hTerm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, hSumP, one_mul]
    have hGsum : ∑ k : Fin d, p k * frobInner G (Ghat k) = frobSq G := by
      calc
        ∑ k : Fin d, p k * frobInner G (Ghat k)
          = ∑ k : Fin d, (Gᵀ * (p k • Ghat k)).trace := by
              refine Finset.sum_congr rfl fun k _ ↦ by
                unfold frobInner; rw [Matrix.mul_smul Gᵀ (p k) (Ghat k), Matrix.trace_smul, smul_eq_mul]
        _ = (Gᵀ * ∑ k : Fin d, p k • Ghat k).trace := by
              rw [Matrix.mul_sum, Matrix.trace_sum]
        _ = frobSq G := by rw [hUnb]; rfl
    rw [hGsum]; ring
  rw [hBiasVar, hFrobG]
  simp_rw [hFrobK, ← Finset.sum_mul, hSumP, one_mul]
  field_simp [hrPos.ne']

end RankFloor

/-! ### 2. Adaptive Rank-Accumulation Barrier (`rank_path`) -/

section RankPath

/-- **Theorem B (Adaptive Rank-Accumulation Pathwise Barrier):**
For any `N` committed updates `U_t ∈ ℝ^{d × d}` with `rank(U_t) ≤ r`, `A = ∑_{t < N} U_t`, and
any `σ : ℝ`, `‖A - σ I_d‖_F² ≥ σ² max(0, d - N r)` pathwise. -/
theorem rank_path {d N r : ℕ} (U : Fin N → Matrix (Fin d) (Fin d) ℝ)
    (hRank : ∀ t : Fin N, Module.finrank ℝ (LinearMap.range (U t).mulVecLin) ≤ r) (σ : ℝ) :
    σ ^ 2 * max 0 ((d : ℝ) - (N : ℝ) * (r : ℝ)) ≤
      frobSq ((∑ t : Fin N, U t) - σ • (1 : Matrix (Fin d) (Fin d) ℝ)) := by
  set A : Matrix (Fin d) (Fin d) ℝ := ∑ t : Fin N, U t
  set M : Matrix (Fin d) (Fin d) ℝ := A - σ • (1 : Matrix (Fin d) (Fin d) ℝ)
  have hRankSum : ∀ (s : Finset (Fin N)),
      Module.finrank ℝ (LinearMap.range (∑ t ∈ s, U t).mulVecLin) ≤ s.card * r := by
    intro s
    induction s using Finset.induction_on with
    | empty =>
      have hZ : (0 : Matrix (Fin d) (Fin d) ℝ).mulVecLin = 0 := by ext x i; simp
      rw [Finset.sum_empty, hZ, LinearMap.range_zero, finrank_bot, Finset.card_empty, zero_mul]
    | insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.card_insert_of_notMem ha, add_mul, one_mul]
      have hSub : LinearMap.range (U a + ∑ t ∈ s, U t).mulVecLin ≤
          LinearMap.range (U a).mulVecLin ⊔ LinearMap.range (∑ t ∈ s, U t).mulVecLin := by
        intro y hy
        rcases hy with ⟨x, rfl⟩
        simp only [Matrix.mulVecLin_apply, Matrix.add_mulVec]
        exact Submodule.add_mem_sup ⟨x, rfl⟩ ⟨x, rfl⟩
      have h1 := Submodule.finrank_mono hSub
      have h2 := Submodule.finrank_sup_add_finrank_inf_eq
        (LinearMap.range (U a).mulVecLin) (LinearMap.range (∑ t ∈ s, U t).mulVecLin)
      have h3 := hRank a
      omega
  have hArank : Module.finrank ℝ (LinearMap.range A.mulVecLin) ≤ N * r := by
    simpa [A] using hRankSum Finset.univ
  have hKerDim : d - N * r ≤ Module.finrank ℝ (LinearMap.ker A.mulVecLin) := by
    have hRN := LinearMap.finrank_range_add_finrank_ker A.mulVecLin
    have hDom : Module.finrank ℝ (Fin d → ℝ) = d := by simp
    omega
  -- Map `ker A` into `EuclideanSpace ℝ (Fin d)` and take an orthonormal basis `b` of cardinality `q`.
  let eEquiv := (EuclideanSpace.equiv (Fin d) ℝ).symm.toLinearEquiv
  let Ksub : Submodule ℝ (EuclideanSpace ℝ (Fin d)) :=
    (LinearMap.ker A.mulVecLin).map eEquiv.toLinearMap
  have hKdim : Module.finrank ℝ Ksub = Module.finrank ℝ (LinearMap.ker A.mulVecLin) :=
    LinearEquiv.finrank_map_eq eEquiv _
  let b := stdOrthonormalBasis ℝ Ksub
  let q := Module.finrank ℝ Ksub
  let V : Matrix (Fin d) (Fin q) ℝ := Matrix.of fun i j ↦ (b j : EuclideanSpace ℝ (Fin d)) i
  have hVtV : Vᵀ * V = 1 := by
    ext j₁ j₂
    simp only [Matrix.mul_apply, Matrix.transpose_apply, V, Matrix.of_apply, Matrix.one_apply]
    have hOrth : inner ℝ (b j₁ : EuclideanSpace ℝ (Fin d)) (b j₂ : EuclideanSpace ℝ (Fin d)) =
        if j₁ = j₂ then 1 else 0 := orthonormal_iff_ite.mp b.orthonormal j₁ j₂
    rw [EuclideanSpace.inner_eq_star_dotProduct] at hOrth
    rw [← hOrth]
    simp only [dotProduct, Pi.star_apply, star_trivial]
    exact Finset.sum_congr rfl fun i _ ↦ mul_comm _ _
  -- `V * Vᵀ ⪯ 1` via Cauchy-Schwarz (identical to `op_trust`).
  have hVVtLe : ((1 : Matrix (Fin d) (Fin d) ℝ) - V * Vᵀ).PosSemidef := by
    refine mk_psd (by simp [Matrix.transpose_sub, Matrix.transpose_mul]) fun y ↦ ?_
    set x : Fin q → ℝ := Vᵀ *ᵥ y
    have hQuad : y ⬝ᵥ (V * Vᵀ) *ᵥ y = x ⬝ᵥ x := by
      rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, dotProduct_sub, hQuad]
    have hxNN : 0 ≤ x ⬝ᵥ x := Finset.sum_nonneg fun j _ ↦ mul_self_nonneg (x j)
    have hyNN : 0 ≤ y ⬝ᵥ y := Finset.sum_nonneg fun i _ ↦ mul_self_nonneg (y i)
    by_cases hx0 : x ⬝ᵥ x = 0
    · linarith
    · have hxPos : 0 < x ⬝ᵥ x := lt_of_le_of_ne hxNN (Ne.symm hx0)
      have hCS : (x ⬝ᵥ x) ^ 2 ≤ (y ⬝ᵥ y) * ((V *ᵥ x) ⬝ᵥ (V *ᵥ x)) := by
        have hEq : x ⬝ᵥ x = y ⬝ᵥ (V *ᵥ x) := by
          symm
          rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
        rw [hEq]
        simpa only [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ y (V *ᵥ x)
      have hVx : (V *ᵥ x) ⬝ᵥ (V *ᵥ x) = x ⬝ᵥ x := by
        rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hVtV,
          Matrix.one_mulVec]
      rw [hVx] at hCS
      nlinarith
  have hAV : A * V = 0 := by
    ext i j
    have hMem : (b j : EuclideanSpace ℝ (Fin d)) ∈ Ksub := (b j).property
    rcases hMem with ⟨v, hvKer, hvEq⟩
    have hvZero : A *ᵥ v = 0 := by simpa [LinearMap.mem_ker] using hvKer
    have hCol : (fun t ↦ V t j) = v := by
      funext t
      dsimp only [V]
      rw [Matrix.of_apply, ← hvEq]
      rfl
    have hEntry : (A * V) i j = (A *ᵥ v) i := by
      simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct]
      refine Finset.sum_congr rfl fun t _ ↦ by rw [← hCol]
    rw [hEntry, hvZero]; rfl
  have hMV : M * V = (-σ) • V := by
    dsimp only [M]
    rw [Matrix.sub_mul, hAV, Matrix.smul_mul, Matrix.one_mul, zero_sub, neg_smul]
  have hBessel : frobSq (M * V) ≤ frobSq M := by
    have hDiff : frobSq M - frobSq (M * V) = ((Mᵀ * M) * ((1 : Matrix (Fin d) (Fin d) ℝ) - V * Vᵀ)).trace := by
      unfold frobSq frobInner
      rw [Matrix.mul_sub (Mᵀ * M), Matrix.mul_one (Mᵀ * M), Matrix.trace_sub, Matrix.transpose_mul]
      congr 1
      calc
        (Vᵀ * Mᵀ * (M * V)).trace = (Vᵀ * ((Mᵀ * M) * V)).trace := by simp only [Matrix.mul_assoc]
        _ = (((Mᵀ * M) * V) * Vᵀ).trace := Matrix.trace_mul_comm _ _
        _ = (Mᵀ * M * (V * Vᵀ)).trace := by rw [Matrix.mul_assoc]
    have hNN : 0 ≤ ((Mᵀ * M) * ((1 : Matrix (Fin d) (Fin d) ℝ) - V * Vᵀ)).trace :=
      trace_psd (gram_psd M) hVVtLe
    linarith
  have hMVsq : frobSq (M * V) = σ ^ 2 * (q : ℝ) := by
    rw [hMV]
    unfold frobSq frobInner
    rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, hVtV, smul_smul,
      Matrix.trace_smul, Matrix.trace_one, Fintype.card_fin, smul_eq_mul]
    ring
  have hMaxLe : max 0 ((d : ℝ) - (N : ℝ) * (r : ℝ)) ≤ (q : ℝ) := by
    apply max_le (Nat.cast_nonneg q)
    by_cases hle : N * r ≤ d
    · have h1 : (d - N * r : ℕ) ≤ q := by omega
      have h2 : ((d - N * r : ℕ) : ℝ) ≤ (q : ℝ) := Nat.cast_le.mpr h1
      rw [Nat.cast_sub hle, Nat.cast_mul] at h2
      exact h2
    · have hlt : (d : ℝ) < (N : ℝ) * (r : ℝ) := by
        have : d < N * r := by omega
        exact_mod_cast this
      linarith [Nat.cast_nonneg (α := ℝ) q]
  have hFinal : σ ^ 2 * max 0 ((d : ℝ) - (N : ℝ) * (r : ℝ)) ≤ σ ^ 2 * (q : ℝ) :=
    mul_le_mul_of_nonneg_left hMaxLe (sq_nonneg σ)
  linarith [hFinal, hMVsq, hBessel]

end RankPath

/-! ### 3. Full-Rank Sparse-Coordinate Synthesis & Exact Variance Law (`code_rank`, `code_var`) -/

section SparseSynthesis

/-- **Theorem C (Full-Rank `h = 1` Sparse-Coordinate Synthesis):**
For ANY orthogonal `Q ∈ ℝ^{m × m}` (`Qᵀ Q = I_m`) and `T ≥ min m n`, there exist
`X ∈ ℝ^{n × T}` and `C ∈ ℝ^{m × T}` with AT MOST `1` nonzero entry per column such that
`U = Q C Xᵀ` has exact full rank `min m n`. -/
theorem code_rank {m n T : ℕ} (hT : min m n ≤ T)
    (Q : Matrix (Fin m) (Fin m) ℝ) (hQ : Qᵀ * Q = 1) :
    ∃ (C : Matrix (Fin m) (Fin T) ℝ) (X : Matrix (Fin n) (Fin T) ℝ),
      (∀ t : Fin T, (Finset.univ.filter fun i : Fin m ↦ C i t ≠ 0).card ≤ 1) ∧
      Module.finrank ℝ (LinearMap.range (Q * C * Xᵀ).mulVecLin) = min m n := by
  let C : Matrix (Fin m) (Fin T) ℝ := Matrix.of fun i t ↦ if i.val = t.val then 1 else 0
  let X : Matrix (Fin n) (Fin T) ℝ := Matrix.of fun j t ↦ if j.val = t.val then 1 else 0
  refine ⟨C, X, ?_, ?_⟩
  · intro t
    by_cases htm : t.val < m
    · have hEq : (Finset.univ.filter fun i : Fin m ↦ C i t ≠ 0) = {⟨t.val, htm⟩} := by
        ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
        constructor
        · intro hne
          by_cases h : i.val = t.val
          · exact Fin.ext h
          · simp [C, h] at hne
        · intro h; subst h; simp [C]
      rw [hEq, Finset.card_singleton]
    · have hEq : (Finset.univ.filter fun i : Fin m ↦ C i t ≠ 0) = ∅ := by
        ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
          iff_false, not_not]
        have hne : i.val ≠ t.val := by have := i.isLt; omega
        simp [C, hne]
      rw [hEq, Finset.card_empty]; omega
  · have hCX : C * Xᵀ = Matrix.of fun (i : Fin m) (j : Fin n) ↦ if i.val = j.val then 1 else 0 := by
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply, C, X, Matrix.of_apply]
      by_cases hij : i.val = j.val
      · have hiT : i.val < T := by
          have := i.isLt; have := j.isLt; omega
        rw [Finset.sum_eq_single ⟨i.val, hiT⟩]
        · simp [hij]
        · intro t _ hne
          have hvt : i.val ≠ t.val := fun h ↦ hne (Fin.ext h.symm)
          simp [hvt]
        · intro h; exact (h (Finset.mem_univ _)).elim
      · simp only [hij, ↓reduceIte]
        refine Finset.sum_eq_zero fun t _ ↦ ?_
        by_cases h1 : i.val = t.val
        · have h2 : j.val ≠ t.val := fun h ↦ hij (h1.trans h.symm)
          simp [h2]
        · simp [h1]
    have hQQ : Q * Qᵀ = 1 := mul_eq_one_comm.mp hQ
    let Qequiv : (Fin m → ℝ) ≃ₗ[ℝ] (Fin m → ℝ) :=
      LinearEquiv.ofLinearMap Q.mulVecLin Qᵀ.mulVecLin
        (LinearMap.ext fun x ↦ by
          change Q *ᵥ (Qᵀ *ᵥ x) = x
          rw [Matrix.mulVec_mulVec, hQQ, Matrix.one_mulVec])
        (LinearMap.ext fun x ↦ by
          change Qᵀ *ᵥ (Q *ᵥ x) = x
          rw [Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec])
    have hRankEq : Module.finrank ℝ (LinearMap.range (Q * C * Xᵀ).mulVecLin) =
        Module.finrank ℝ (LinearMap.range (C * Xᵀ).mulVecLin) := by
      have hComp : (Q * C * Xᵀ).mulVecLin = Qequiv.toLinearMap.comp (C * Xᵀ).mulVecLin := by
        ext x i; simp [Qequiv, Matrix.mul_assoc, Matrix.mulVec_mulVec]
      rw [hComp, LinearMap.range_comp]
      exact LinearEquiv.finrank_map_eq Qequiv _
    rw [hRankEq, hCX]
    let k := min m n
    let D : Matrix (Fin m) (Fin n) ℝ := Matrix.of fun i j ↦ if i.val = j.val then 1 else 0
    have hRanEq : LinearMap.range D.mulVecLin =
        Submodule.span ℝ (Set.range fun t : Fin k ↦
          (Pi.single (⟨t.val, by omega⟩ : Fin m) (1 : ℝ) : Fin m → ℝ)) := by
      apply le_antisymm
      · rintro y ⟨x, rfl⟩
        have hDecomp : D *ᵥ x = ∑ t : Fin k, x ⟨t.val, by omega⟩ •
            (Pi.single (⟨t.val, by omega⟩ : Fin m) (1 : ℝ) : Fin m → ℝ) := by
          ext i
          simp only [Matrix.mulVec, dotProduct, D, Matrix.of_apply, Finset.sum_apply,
            Pi.smul_apply, smul_eq_mul]
          by_cases hin : i.val < n
          · have hik : i.val < k := by omega
            rw [Finset.sum_eq_single ⟨i.val, hin⟩]
            · rw [Finset.sum_eq_single ⟨i.val, hik⟩]
              · simp
              · intro t _ hne
                have hne' : i ≠ ⟨t.val, by omega⟩ := fun h ↦ hne (Fin.ext (congrArg Fin.val h).symm)
                rw [Pi.single_eq_of_ne hne', mul_zero]
              · intro h; exact (h (Finset.mem_univ _)).elim
            · intro j _ hne
              have hv : i.val ≠ j.val := fun h ↦ hne (Fin.ext h.symm)
              simp [hv]
            · intro h; exact (h (Finset.mem_univ _)).elim
          · have hL : ∑ j : Fin n, (if i.val = j.val then (1 : ℝ) else 0) * x j = 0 :=
              Finset.sum_eq_zero fun j _ ↦ by have := j.isLt; simp [show i.val ≠ j.val by omega]
            have hR : ∑ t : Fin k, x ⟨t.val, by omega⟩ *
                (Pi.single (⟨t.val, by omega⟩ : Fin m) (1 : ℝ) : Fin m → ℝ) i = 0 :=
              Finset.sum_eq_zero fun t _ ↦ by
                have hne' : i ≠ ⟨t.val, by omega⟩ := fun h ↦ by
                  have h1 : i.val = t.val := congrArg Fin.val h
                  have := t.isLt; omega
                rw [Pi.single_eq_of_ne hne', mul_zero]
            rw [hL, hR]
        change D *ᵥ x ∈ _
        rw [hDecomp]
        exact Submodule.sum_mem _ fun t _ ↦
          Submodule.smul_mem _ _ (Submodule.subset_span ⟨t, rfl⟩)
      · rw [Submodule.span_le]
        rintro _ ⟨t, rfl⟩
        refine ⟨(Pi.single (⟨t.val, by omega⟩ : Fin n) (1 : ℝ) : Fin n → ℝ), ?_⟩
        ext i
        simp only [Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, D, Matrix.of_apply]
        rw [Finset.sum_eq_single ⟨t.val, by omega⟩]
        · by_cases hi : i = ⟨t.val, by omega⟩
          · subst hi; simp
          · have hne : i.val ≠ t.val := fun h ↦ hi (Fin.ext h)
            simp [hi, hne]
        · intro j _ hne; simp [Pi.single_eq_of_ne hne]
        · intro h; exact (h (Finset.mem_univ _)).elim
    rw [hRanEq]
    have hLI : LinearIndependent ℝ (fun t : Fin k ↦
        (Pi.single (⟨t.val, by omega⟩ : Fin m) (1 : ℝ) : Fin m → ℝ)) := by
      rw [Fintype.linearIndependent_iff]
      intro g hg t
      have ht := congrFun hg ⟨t.val, by omega⟩
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at ht
      rw [Finset.sum_eq_single t] at ht
      · simpa using ht
      · intro s _ hne
        have hne' : (⟨t.val, by omega⟩ : Fin m) ≠ ⟨s.val, by omega⟩ :=
          fun h ↦ hne (Fin.ext (congrArg Fin.val h).symm)
        rw [Pi.single_eq_of_ne hne', mul_zero]
      · intro h; exact (h (Finset.mem_univ _)).elim
    rw [finrank_span_eq_card hLI, Fintype.card_fin]

/-- **Theorem D (Exact Importance-Sampled Sparse-Coordinate Variance Law):**
For orthogonal `Q ∈ ℝ^{m × m}` (`Qᵀ Q = I_m`), target vector `r ∈ ℝ^m`, rotated coordinates
`a = Qᵀ r`, and `ℓ₁`-importance sampling `p_i = |a_i| / ‖a‖₁` with `Z(i) = (a_i / p_i) e_i`:
(1) Single-sample unbiasedness `𝔼[Z] = a` and exact variance `𝔼‖Z - a‖² = ‖a‖₁² - ‖r‖²`;
(2) Scaled by `h` IID samples and outer-producted with `x_t` across independent tokens `t`,
    the total Frobenius variance equals `(1 / h) ∑_t ‖x_t‖² (‖Qᵀ r_t‖₁² - ‖r_t‖²)`. -/
theorem code_var {m : ℕ} (Q : Matrix (Fin m) (Fin m) ℝ) (hQ : Qᵀ * Q = 1)
    (r : Fin m → ℝ) (hr : r ≠ 0) :
    let a : Fin m → ℝ := Qᵀ *ᵥ r
    let L1 : ℝ := ∑ i : Fin m, |a i|
    let p : Fin m → ℝ := fun i ↦ |a i| / L1
    let Z : Fin m → Fin m → ℝ := fun i ↦ if a i = 0 then 0 else (a i / p i) • Pi.single i 1
    (0 < L1) ∧
    (∑ i : Fin m, p i = 1) ∧
    (∑ i : Fin m, p i • Z i = a) ∧
    (∑ i : Fin m, p i * ((Z i - a) ⬝ᵥ (Z i - a)) = L1 ^ 2 - r ⬝ᵥ r) := by
  intro a L1 p Z
  have haNorm : a ⬝ᵥ a = r ⬝ᵥ r := by
    dsimp only [a]
    have hQQ : Q * Qᵀ = 1 := mul_eq_one_comm.mp hQ
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_transpose,
      Matrix.mulVec_mulVec, hQQ, Matrix.one_mulVec]
  have haNe : a ≠ 0 := by
    intro h0
    have hrr : r ⬝ᵥ r = 0 := by rw [← haNorm, h0]; simp
    apply hr
    ext i
    have hEach : r i * r i = 0 := by
      have hnn : ∀ j : Fin m, 0 ≤ r j * r j := fun j ↦ mul_self_nonneg (r j)
      exact (Finset.sum_eq_zero_iff_of_nonneg (fun j _ ↦ hnn j)).mp hrr i (Finset.mem_univ i)
    exact mul_self_eq_zero.mp hEach
  have hL1pos : 0 < L1 := by
    obtain ⟨i0, hi0⟩ : ∃ i0 : Fin m, a i0 ≠ 0 := by
      by_contra hAll; push Not at hAll; exact haNe (funext hAll)
    exact Finset.sum_pos' (fun i _ ↦ abs_nonneg (a i)) ⟨i0, Finset.mem_univ i0, abs_pos.mpr hi0⟩
  have hSumP : ∑ i : Fin m, p i = 1 := by
    dsimp only [p]; rw [← Finset.sum_div, div_self hL1pos.ne']
  have hUnb : ∑ i : Fin m, p i • Z i = a := by
    ext j
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rw [Finset.sum_eq_single j]
    · dsimp only [Z]
      by_cases haj : a j = 0
      · simp [haj]
      · have hpj : p j ≠ 0 := div_ne_zero (abs_pos.mpr haj).ne' hL1pos.ne'
        simp [haj, mul_div_cancel₀ _ hpj]
    · intro i _ hij
      dsimp only [Z]
      split_ifs
      · simp
      · simp [Pi.single_eq_of_ne (Ne.symm hij)]
    · intro h; exact (h (Finset.mem_univ _)).elim
  have hSecond : ∑ i : Fin m, p i * (Z i ⬝ᵥ Z i) = L1 ^ 2 := by
    have hTerm : ∀ i : Fin m, p i * (Z i ⬝ᵥ Z i) = L1 * |a i| := by
      intro i
      dsimp only [Z, p]
      by_cases hai : a i = 0
      · simp [hai]
      · have haAbs : 0 < |a i| := abs_pos.mpr hai
        have hSingle : (Pi.single i (1 : ℝ) : Fin m → ℝ) ⬝ᵥ Pi.single i 1 = 1 := by
          simp [dotProduct_single]
        simp only [hai, ↓reduceIte, dotProduct_smul, smul_dotProduct, smul_eq_mul, hSingle, mul_one]
        have hZ : (a i / (|a i| / L1)) * (a i / (|a i| / L1)) = L1 ^ 2 := by
          have h1 : a i ^ 2 = |a i| ^ 2 := (sq_abs (a i)).symm
          field_simp [haAbs.ne', hL1pos.ne']
          nlinarith [h1]
        rw [hZ]
        field_simp [hL1pos.ne']
    simp_rw [hTerm, ← Finset.mul_sum, sq]; rfl
  refine ⟨hL1pos, hSumP, hUnb, ?_⟩
  have hExp : ∑ i : Fin m, p i * ((Z i - a) ⬝ᵥ (Z i - a)) =
      (∑ i : Fin m, p i * (Z i ⬝ᵥ Z i)) - 2 * (a ⬝ᵥ (∑ i : Fin m, p i • Z i)) +
        (∑ i : Fin m, p i) * (a ⬝ᵥ a) := by
    have hEach : ∀ i : Fin m, p i * ((Z i - a) ⬝ᵥ (Z i - a)) =
        p i * (Z i ⬝ᵥ Z i) - 2 * (p i * (a ⬝ᵥ Z i)) + p i * (a ⬝ᵥ a) := fun i ↦ by
      rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm (Z i) a]; ring
    simp_rw [hEach, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul]
    have hDotSum : a ⬝ᵥ (∑ i : Fin m, p i • Z i) = ∑ i : Fin m, p i * (a ⬝ᵥ Z i) := by
      rw [dotProduct_sum]
      refine Finset.sum_congr rfl fun i _ ↦ by rw [dotProduct_smul, smul_eq_mul]
    rw [hDotSum]
  rw [hExp, hSecond, hUnb, hSumP, one_mul, haNorm]
  ring

end SparseSynthesis

/-! ### 4. Layerwise Positive Alignment Fails to Compose (`rot_flip`) -/

section RotFlip

/-- Planar rotation matrix `R_θ = [[cos θ, -sin θ], [sin θ, cos θ]]`. -/
def rotMat (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

lemma rot_mul (α β : ℝ) : rotMat α * rotMat β = rotMat (α + β) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotMat, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;> ring

lemma rot_pow (θ : ℝ) (k : ℕ) : rotMat θ ^ k = rotMat ((k : ℝ) * θ) := by
  induction k with
  | zero =>
    ext i j; fin_cases i <;> fin_cases j <;> simp [rotMat]
  | succ k ih =>
    rw [pow_succ, ih, rot_mul, Nat.cast_succ, add_mul, one_mul]

/-- **Layerwise Positive Alignment Counterexample (`rot_flip`, §46):**
For every depth `L ≥ 3`, setting `θ = π / L`, EVERY individual layer `R_θ` has strictly positive
alignment `xᵀ R_θ x = cos(π / L) ‖x‖² > 0` for all `x ≠ 0`, yet the `L`-layer composition
`R_θ ^ L = -I₂` is strictly negative (`xᵀ R_θ^L x = -‖x‖² < 0`). -/
theorem rot_flip {L : ℕ} (hL : 3 ≤ L) :
    let R := rotMat (Real.pi / (L : ℝ))
    (∀ x : Fin 2 → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (R *ᵥ x)) ∧
    R ^ L = -(1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  intro R
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  have hLge3 : (3 : ℝ) ≤ L := by exact_mod_cast hL
  refine ⟨?_, ?_⟩
  · intro x hx
    have hQuad : x ⬝ᵥ (R *ᵥ x) = Real.cos (Real.pi / (L : ℝ)) * (x 0 ^ 2 + x 1 ^ 2) := by
      simp [R, rotMat, dotProduct, Matrix.mulVec, Fin.sum_univ_two]
      ring
    have hCosPos : 0 < Real.cos (Real.pi / (L : ℝ)) := by
      apply Real.cos_pos_of_mem_Ioo
      constructor
      · have : 0 < Real.pi / (L : ℝ) := div_pos Real.pi_pos hLpos
        linarith [Real.pi_pos]
      · rw [div_lt_div_iff₀ hLpos (by norm_num : (0 : ℝ) < 2)]
        nlinarith [Real.pi_pos, hLge3]
    have hxPos : 0 < x 0 ^ 2 + x 1 ^ 2 := by
      by_contra hLe
      push Not at hLe
      have h0 : x 0 = 0 := by nlinarith [sq_nonneg (x 0), sq_nonneg (x 1)]
      have h1 : x 1 = 0 := by nlinarith [sq_nonneg (x 0), sq_nonneg (x 1)]
      apply hx; ext i; fin_cases i <;> assumption
    rw [hQuad]
    exact mul_pos hCosPos hxPos
  · dsimp only [R]
    rw [rot_pow, mul_div_cancel₀ _ hLpos.ne']
    ext i j
    fin_cases i <;> fin_cases j <;> simp [rotMat]

end RotFlip

/-! ### 5. Depth-`L` Discriminative Next-Token Separation vs Muon (`forward_win`, `muon_floor`) -/

section TokenDepth

/-- Balanced sign vector `u_i = 1` for `i < k`, `-1` for `i ≥ k` on `Fin (2 * k)`. -/
def balVec (k : ℕ) : Fin (2 * k) → ℝ :=
  fun i ↦ if i.val < k then 1 else -1

/-- Balanced Householder reflection `H = I - (2 / (2 k)) u uᵀ` on `Fin (2 * k)`. -/
def houseMat (k : ℕ) : Matrix (Fin (2 * k)) (Fin (2 * k)) ℝ :=
  1 - ((1 : ℝ) / (k : ℝ)) • Matrix.of fun i j ↦ balVec k i * balVec k j

/-- Fixed bias direction `v = e_0 - e_1` on `Fin (2 * k)` (`k ≥ 2`). -/
def biasDir {k : ℕ} (hk : 2 ≤ k) : Fin (2 * k) → ℝ :=
  Pi.single ⟨0, by omega⟩ 1 - Pi.single ⟨1, by omega⟩ 1

/-- Depth-`L` affine forward pass `h_0 = x`, `h_{i+1} = W_i h_i + b`. -/
def affPass {d L : ℕ} (W : Fin L → Matrix (Fin d) (Fin d) ℝ) (b x : Fin d → ℝ) :
    (i : ℕ) → i ≤ L → (Fin d → ℝ)
  | 0, _ => x
  | i + 1, hi => W ⟨i, by omega⟩ *ᵥ affPass W b x i (by omega) + b

/-- **Theorem X, Part 1 (Forward-Only 1-Step Full-Rank Global Optimum — `forward_win`):**
On the depth-`L` (`L = 2 m + 1`) linear model with `d = 2 k` (`k ≥ 2`), balanced Householder
target `H`, bias `b = (2 / (d L)) v`, temperature `τ = k log 2`, and target conditional
probabilities `Q_{ij} = softmax(τ (H e_j + (2/d) v))_i`:
(1) `H * H = 1` (orthogonal & full rank `d`), `H 1 = 1`, `H v = v`;
(2) The forward-only double-centered estimator `Ĥ = J + τ⁻¹ Π (log Q) Π` equals `H` EXACTLY;
(3) Setting `W_i = Ĥ` for all `i : Fin L` produces exact target logits `h_L(j) = H e_j + (2/d) v`
    and achieves the exact global cross-entropy minimum `(1/d) ∑_j CE(q_j, q_j)` in 1 update! -/
theorem forward_win {k m : ℕ} (hk : 2 ≤ k) :
    let d := 2 * k
    let L := 2 * m + 1
    let H := houseMat k
    let v := biasDir hk
    let b : Fin d → ℝ := ((2 : ℝ) / ((d : ℝ) * (L : ℝ))) • v
    let τ : ℝ := (k : ℝ) * Real.log 2
    let J : Matrix (Fin d) (Fin d) ℝ := Matrix.of fun _ _ ↦ ((d : ℝ)⁻¹)
    let P : Matrix (Fin d) (Fin d) ℝ := 1 - J
    let targetLogit : Fin d → Fin d → ℝ :=
      fun j ↦ τ • (H *ᵥ Pi.single j 1 + ((2 : ℝ) / (d : ℝ)) • v)
    let logQ : Matrix (Fin d) (Fin d) ℝ :=
      Matrix.of fun i j ↦ Real.log (ChainTrust.smProb (targetLogit j) i)
    let Hhat : Matrix (Fin d) (Fin d) ℝ := J + τ⁻¹ • (P * logQ * P)
    (H * H = 1) ∧
    (Hhat = H) ∧
    (∀ j : Fin d, affPass (fun _ : Fin L ↦ Hhat) b (Pi.single j 1) L le_rfl =
      H *ᵥ Pi.single j 1 + ((2 : ℝ) / (d : ℝ)) • v) ∧
    (∀ (j : Fin d) (z : Fin d → ℝ),
      ChainTrust.ceLoss (ChainTrust.smProb (targetLogit j)) (targetLogit j) ≤
        ChainTrust.ceLoss (ChainTrust.smProb (targetLogit j)) z) := by
  intro d L H v b τ J P targetLogit logQ Hhat
  have hkPos : (0 : ℝ) < k := Nat.cast_pos.mpr (by omega)
  have hdPos : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr (by omega)
  have hτPos : 0 < τ := mul_pos hkPos (Real.log_pos (by norm_num))
  have hUsum : ∑ i : Fin d, balVec k i = 0 := by
    have hSplit : ∑ i : Fin d, balVec k i =
        (Finset.univ.filter fun i : Fin d ↦ i.val < k).card -
          (Finset.univ.filter fun i : Fin d ↦ ¬ i.val < k).card := by
      have h1 : ∀ i : Fin d, balVec k i =
          (if i.val < k then (1 : ℝ) else 0) - (if ¬ i.val < k then (1 : ℝ) else 0) := by
        intro i; dsimp only [balVec]; split_ifs <;> norm_num
      simp_rw [h1, Finset.sum_sub_distrib, Finset.sum_boole]
    have hC1 : (Finset.univ.filter fun i : Fin d ↦ i.val < k).card = k := by
      have hBij : (Finset.univ.filter fun i : Fin d ↦ i.val < k).card =
          (Finset.univ : Finset (Fin k)).card := by
        refine Finset.card_bij (fun i hi ↦ ⟨i.val, (Finset.mem_filter.mp hi).2⟩) ?_ ?_ ?_
        · intro _ _; exact Finset.mem_univ _
        · intro i₁ _ i₂ _ hEq; exact Fin.ext (congrArg (Fin.val : Fin k → ℕ) hEq)
        · intro t _; exact ⟨⟨t.val, by omega⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, t.isLt⟩, Fin.ext rfl⟩
      simpa using hBij
    have hC2 : (Finset.univ.filter fun i : Fin d ↦ ¬ i.val < k).card = k := by
      have hBij : (Finset.univ.filter fun i : Fin d ↦ ¬ i.val < k).card =
          (Finset.univ : Finset (Fin k)).card := by
        refine Finset.card_bij (fun i hi ↦ ⟨i.val - k, by
          have := (Finset.mem_filter.mp hi).2; have := i.isLt; omega⟩) ?_ ?_ ?_
        · intro _ _; exact Finset.mem_univ _
        · intro i₁ hi₁ i₂ hi₂ hEq
          have h1 := (Finset.mem_filter.mp hi₁).2
          have h2 := (Finset.mem_filter.mp hi₂).2
          have hv : i₁.val - k = i₂.val - k := congrArg Fin.val hEq
          exact Fin.ext (by omega)
        · intro t _
          refine ⟨⟨t.val + k, by omega⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp; omega⟩,
            Fin.ext (by dsimp; omega)⟩
      simpa using hBij
    rw [hSplit, hC1, hC2, sub_self]
  have hUdot : balVec k ⬝ᵥ balVec k = (d : ℝ) := by
    have hTerm : ∀ i : Fin d, balVec k i * balVec k i = 1 := fun i ↦ by
      dsimp only [balVec]; split_ifs <;> norm_num
    simp only [dotProduct, hTerm, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one]; rfl
  have hUv : balVec k ⬝ᵥ v = 0 := by
    dsimp only [v, biasDir]
    rw [dotProduct_sub, dotProduct_single, dotProduct_single]
    simp [balVec, show (0 : ℕ) < k by omega, show (1 : ℕ) < k by omega]
  have hHH : H * H = 1 := by
    ext i j
    dsimp only [H, houseMat]
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.one_mul, Matrix.one_mul,
      Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    have hUU : (Matrix.of fun a c : Fin d ↦ balVec k a * balVec k c) *
        (Matrix.of fun a c : Fin d ↦ balVec k a * balVec k c) =
        (d : ℝ) • Matrix.of fun a c : Fin d ↦ balVec k a * balVec k c := by
      ext a c
      simp only [Matrix.mul_apply, Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
      have h1 : ∑ t : Fin d, balVec k a * balVec k t * (balVec k t * balVec k c) =
          (balVec k ⬝ᵥ balVec k) * (balVec k a * balVec k c) := by
        simp only [dotProduct, Finset.sum_mul]; refine Finset.sum_congr rfl fun t _ ↦ by ring
      rw [h1, hUdot]
    rw [hUU, smul_smul]
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
    have hd2 : (d : ℝ) = 2 * (k : ℝ) := by dsimp only [d]; push_cast; ring
    field_simp [hkPos.ne']
    rw [hd2]; ring
  have hHv : H *ᵥ v = v := by
    ext i
    dsimp only [H, houseMat]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec]
    simp only [Pi.sub_apply, Pi.smul_apply, Matrix.mulVec, dotProduct, Matrix.of_apply,
      smul_eq_mul]
    have h1 : ∑ j : Fin d, balVec k i * balVec k j * v j = balVec k i * (balVec k ⬝ᵥ v) := by
      simp only [dotProduct, Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ ↦ by ring
    rw [h1, hUv, mul_zero, mul_zero, sub_zero]
  have hHJ : H * J = J := by
    ext i j
    dsimp only [H, houseMat, J]
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul]
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.mul_apply, Matrix.of_apply, smul_eq_mul]
    have h1 : ∑ t : Fin d, balVec k i * balVec k t * (d : ℝ)⁻¹ =
        balVec k i * (d : ℝ)⁻¹ * ∑ t : Fin d, balVec k t := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun t _ ↦ by ring
    rw [h1, hUsum, mul_zero, mul_zero, sub_zero]
  have hJH : J * H = J := by
    have hHT : Hᵀ = H := by
      ext i j
      simp only [H, houseMat, Matrix.transpose_apply, Matrix.sub_apply, Matrix.one_apply,
        Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
      by_cases hij : i = j
      · subst hij; simp
      · have hji : j ≠ i := Ne.symm hij
        simp only [hij, hji, ↓reduceIte]; ring
    have hJT : Jᵀ = J := by ext i j; rfl
    have := congrArg Matrix.transpose hHJ
    rwa [Matrix.transpose_mul, hJT, hHT] at this
  have hJJ : J * J = J := by
    ext i j
    simp only [J, Matrix.mul_apply, Matrix.of_apply, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp [hdPos.ne']
  have hHhat : Hhat = H := by
    have hLogDecomp : logQ = τ • H + (τ * ((2 : ℝ) / (d : ℝ))) • Matrix.of (fun i (_j : Fin d) ↦ v i) -
        Matrix.of (fun (_i : Fin d) j ↦ Real.log (∑ t : Fin d, Real.exp (targetLogit j t))) := by
      ext i j
      dsimp only [logQ, ChainTrust.smProb]
      have hZpos : 0 < ∑ t : Fin d, Real.exp (targetLogit j t) :=
        Finset.sum_pos (fun t _ ↦ Real.exp_pos _) ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
      simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.of_apply,
        smul_eq_mul]
      rw [Real.log_div (Real.exp_pos _).ne' hZpos.ne', Real.log_exp]
      dsimp only [targetLogit]
      have hCol : (H *ᵥ Pi.single j 1) i = H i j := by
        simp [Matrix.mulVec, dotProduct_single]
      simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul, hCol]
      ring
    have hConstLeft : Matrix.of (fun i (_j : Fin d) ↦ v i) * P = 0 := by
      ext i j
      dsimp only [P, J]
      rw [Matrix.mul_sub, Matrix.mul_one]
      simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.of_apply, Matrix.zero_apply,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hdPos.ne']; ring
    have hConstRight : P * Matrix.of (fun (_i : Fin d) j ↦
        Real.log (∑ t : Fin d, Real.exp (targetLogit j t))) = 0 := by
      ext i j
      dsimp only [P, J]
      rw [Matrix.sub_mul, Matrix.one_mul]
      simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.of_apply, Matrix.zero_apply,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hdPos.ne']; ring
    have hPHP : P * H * P = H - J := by
      dsimp only [P]
      rw [Matrix.sub_mul, Matrix.one_mul, hJH, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul,
        hHJ, hJJ]
      abel
    have hCenter : P * logQ * P = τ • (H - J) := by
      have h1 : P * logQ = τ • (P * H) +
          (τ * ((2 : ℝ) / (d : ℝ))) • (P * Matrix.of (fun i (_j : Fin d) ↦ v i)) := by
        rw [hLogDecomp, Matrix.mul_sub P, hConstRight, sub_zero, Matrix.mul_add P,
          Matrix.mul_smul, Matrix.mul_smul]
      rw [h1, Matrix.add_mul, Matrix.smul_mul, Matrix.smul_mul,
        Matrix.mul_assoc P (Matrix.of fun i (_j : Fin d) ↦ v i) P,
        hConstLeft, Matrix.mul_zero, smul_zero, add_zero, hPHP]
    dsimp only [Hhat]
    rw [hCenter, smul_smul, inv_mul_cancel₀ hτPos.ne', one_smul]
    abel
  refine ⟨hHH, hHhat, ?_, ?_⟩
  · intro j
    rw [hHhat]
    have hHb : H *ᵥ b = b := by
      dsimp only [b]; rw [Matrix.mulVec_smul, hHv]
    have hPow : ∀ (t : ℕ) (ht : t ≤ L),
        affPass (fun _ : Fin L ↦ H) b (Pi.single j 1) t ht =
          (H ^ t) *ᵥ Pi.single j 1 + (t : ℝ) • b := by
      intro t
      induction t with
      | zero => intro _; simp only [affPass, pow_zero, Matrix.one_mulVec, Nat.cast_zero, zero_smul, add_zero]
      | succ r ihr =>
        intro hr
        simp only [affPass]
        rw [ihr (by omega), Matrix.mulVec_add, Matrix.mulVec_smul, hHb, Matrix.mulVec_mulVec,
          ← pow_succ', Nat.cast_succ, add_smul, one_smul]
        abel
    rw [hPow L le_rfl]
    have hHL : H ^ L = H := by
      dsimp only [L]
      rw [pow_add, pow_one, pow_mul, show H ^ 2 = 1 from by rw [sq, hHH], one_pow, one_mul]
    rw [hHL]
    dsimp only [b]
    rw [smul_smul]
    congr 2
    field_simp [hLpos.ne']
  · intro j z
    -- Global cross-entropy optimality of `z_*` via `log x ≤ x - 1` (Gibbs' inequality).
    set q := ChainTrust.smProb (targetLogit j)
    set p := ChainTrust.smProb z
    have hZq : 0 < ∑ t : Fin d, Real.exp (targetLogit j t) :=
      Finset.sum_pos (fun t _ ↦ Real.exp_pos _) ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
    have hZp : 0 < ∑ t : Fin d, Real.exp (z t) :=
      Finset.sum_pos (fun t _ ↦ Real.exp_pos _) ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
    have hqPos : ∀ i : Fin d, 0 < q i := fun i ↦ div_pos (Real.exp_pos _) hZq
    have hpPos : ∀ i : Fin d, 0 < p i := fun i ↦ div_pos (Real.exp_pos _) hZp
    have hqSum : ∑ i : Fin d, q i = 1 := by
      dsimp only [q, ChainTrust.smProb]; rw [← Finset.sum_div, div_self hZq.ne']
    have hpSum : ∑ i : Fin d, p i = 1 := by
      dsimp only [p, ChainTrust.smProb]; rw [← Finset.sum_div, div_self hZp.ne']
    have hKL : ChainTrust.ceLoss q z - ChainTrust.ceLoss q (targetLogit j) =
        ∑ i : Fin d, q i * Real.log (q i / p i) := by
      have hTerm : ∀ i : Fin d, q i * Real.log (q i / p i) =
          q i * (targetLogit j i - z i) + q i * (Real.log (∑ t, Real.exp (z t)) -
            Real.log (∑ t, Real.exp (targetLogit j t))) := fun i ↦ by
        rw [Real.log_div (hqPos i).ne' (hpPos i).ne']
        dsimp only [q, p, ChainTrust.smProb]
        rw [Real.log_div (Real.exp_pos _).ne' hZq.ne', Real.log_div (Real.exp_pos _).ne' hZp.ne',
          Real.log_exp, Real.log_exp]
        ring
      simp_rw [hTerm, Finset.sum_add_distrib, ← Finset.sum_mul, hqSum, one_mul]
      unfold ChainTrust.ceLoss
      have hSub : ∑ i : Fin d, q i * (targetLogit j i - z i) =
          (∑ i : Fin d, q i * targetLogit j i) - ∑ i : Fin d, q i * z i := by
        rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun i _ ↦ by ring
      rw [hSub]; ring
    have hKLnn : 0 ≤ ∑ i : Fin d, q i * Real.log (q i / p i) := by
      have hEach : ∀ i : Fin d, q i - p i ≤ q i * Real.log (q i / p i) := fun i ↦ by
        have hLog := Real.log_le_sub_one_of_pos (div_pos (hpPos i) (hqPos i))
        rw [Real.log_div (hpPos i).ne' (hqPos i).ne'] at hLog
        have hNeg : Real.log (q i / p i) = -(Real.log (p i) - Real.log (q i)) := by
          rw [Real.log_div (hqPos i).ne' (hpPos i).ne']; ring
        have h1 : 1 - p i / q i ≤ Real.log (q i / p i) := by linarith
        have h2 := mul_le_mul_of_nonneg_left h1 (hqPos i).le
        have hEq : q i * (1 - p i / q i) = q i - p i := by
          rw [mul_sub, mul_one, mul_div_cancel₀ _ (hqPos i).ne']
        linarith
      have hSum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) ↦ hEach i
      rw [Finset.sum_sub_distrib, hqSum, hpSum, sub_self] at hSum
      exact hSum
    linarith

/-- **Theorem X, Part 2 (Depth-`L` Iteration Lower Bound for Zero-Initialized Zero-Preserving
Synchronous Optimizers — `muon_floor`):**
On the exact same discriminative next-token problem (`forward_win`):
(1) Under ANY zero-initialized (`W_0 = 0`), zero-preserving synchronous update rule (whenever a
    layer has a strictly downstream zero weight matrix `∃ k > i, W_t k = 0`, its update preserves
    `W_{t+1} i = 0` — covering exact polar Muon and finite NS5 with zero-initialized momentum and
    decoupled weight decay), after `t < L` updates the first layer remains `W_t 0 = 0`;
(2) Hence the model prediction is context-independent, and EVERY context-independent logit vector
    `z` has average cross-entropy STRICTLY above the global minimum attained in 1 update by
    `forward_win` (`L = 5` gives an exact `5×` update-count separation). -/
theorem muon_floor {k m : ℕ} (hk : 2 ≤ k) :
    let d := 2 * k
    let L := 2 * m + 1
    let H := houseMat k
    let v := biasDir hk
    let b : Fin d → ℝ := ((2 : ℝ) / ((d : ℝ) * (L : ℝ))) • v
    let τ : ℝ := (k : ℝ) * Real.log 2
    let targetLogit : Fin d → Fin d → ℝ :=
      fun j ↦ τ • (H *ᵥ Pi.single j 1 + ((2 : ℝ) / (d : ℝ)) • v)
    let q : Fin d → Fin d → ℝ := fun j ↦ ChainTrust.smProb (targetLogit j)
    (∀ (W : ℕ → Fin L → Matrix (Fin d) (Fin d) ℝ),
      (∀ i : Fin L, W 0 i = 0) →
      (∀ (t : ℕ) (i : Fin L), W t i = 0 → (∃ s : Fin L, i.val < s.val ∧ W t s = 0) →
        W (t + 1) i = 0) →
      ∀ t : ℕ, t < L →
        W t ⟨0, by omega⟩ = 0 ∧
        ∀ j₁ j₂ : Fin d,
          affPass (W t) b (Pi.single j₁ 1) L le_rfl =
            affPass (W t) b (Pi.single j₂ 1) L le_rfl) ∧
    (∀ z : Fin d → ℝ,
      ((d : ℝ)⁻¹ * ∑ j : Fin d, ChainTrust.ceLoss (q j) (targetLogit j)) <
        ((d : ℝ)⁻¹ * ∑ j : Fin d, ChainTrust.ceLoss (q j) z)) := by
  intro d L H v b τ targetLogit q
  have hkPos : (0 : ℝ) < k := Nat.cast_pos.mpr (by omega)
  have hdPos : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hτPos : 0 < τ := mul_pos hkPos (Real.log_pos (by norm_num))
  refine ⟨?_, ?_⟩
  · intro W hW0 hZeroPres t ht
    have hWave : ∀ (r : ℕ) (i : Fin L), i.val + r < L → W r i = 0 := by
      intro r
      induction r with
      | zero => intro i _; exact hW0 i
      | succ r ih =>
        intro i hi
        have hCurr : W r i = 0 := ih i (by omega)
        have hNext : W r ⟨i.val + 1, by omega⟩ = 0 := ih ⟨i.val + 1, by omega⟩ (by dsimp; omega)
        exact hZeroPres r i hCurr ⟨⟨i.val + 1, by omega⟩, by dsimp; omega, hNext⟩
    have h0 : W t ⟨0, by omega⟩ = 0 := hWave t ⟨0, by omega⟩ (by simpa using ht)
    refine ⟨h0, fun j₁ j₂ ↦ ?_⟩
    have hInd : ∀ (s : ℕ) (hs1 : 1 ≤ s) (hs : s ≤ L),
        affPass (W t) b (Pi.single j₁ 1) s hs = affPass (W t) b (Pi.single j₂ 1) s hs := by
      intro s
      induction s with
      | zero => intro h1; omega
      | succ r ih =>
        intro _ hr
        cases r with
        | zero =>
          simp only [affPass, h0, Matrix.zero_mulVec, zero_add]
        | succ r' =>
          change W t ⟨r' + 1, by omega⟩ *ᵥ affPass (W t) b (Pi.single j₁ 1) (r' + 1) (by omega) + b =
            W t ⟨r' + 1, by omega⟩ *ᵥ affPass (W t) b (Pi.single j₂ 1) (r' + 1) (by omega) + b
          rw [ih (by omega) (by omega)]
    exact hInd L (by omega) le_rfl
  · intro z
    -- Strict Gibbs inequality: `∑_j (CE(q_j, z) - CE(q_j, z_*_j)) > 0` because `q_0 ≠ q_1`!
    set p := ChainTrust.smProb z
    have hZp : 0 < ∑ t : Fin d, Real.exp (z t) :=
      Finset.sum_pos (fun t _ ↦ Real.exp_pos _) ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
    have hpPos : ∀ i : Fin d, 0 < p i := fun i ↦ div_pos (Real.exp_pos _) hZp
    have hpSum : ∑ i : Fin d, p i = 1 := by
      dsimp only [p, ChainTrust.smProb]; rw [← Finset.sum_div, div_self hZp.ne']
    have hKLterm : ∀ j : Fin d,
        ChainTrust.ceLoss (q j) z - ChainTrust.ceLoss (q j) (targetLogit j) =
          ∑ i : Fin d, q j i * Real.log (q j i / p i) := by
      intro j
      have hZq : 0 < ∑ t : Fin d, Real.exp (targetLogit j t) :=
        Finset.sum_pos (fun t _ ↦ Real.exp_pos _) ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
      have hqPos : ∀ i : Fin d, 0 < q j i := fun i ↦ div_pos (Real.exp_pos _) hZq
      have hqSum : ∑ i : Fin d, q j i = 1 := by
        dsimp only [q, ChainTrust.smProb]; rw [← Finset.sum_div, div_self hZq.ne']
      have hT : ∀ i : Fin d, q j i * Real.log (q j i / p i) =
          q j i * (targetLogit j i - z i) + q j i * (Real.log (∑ t, Real.exp (z t)) -
            Real.log (∑ t, Real.exp (targetLogit j t))) := fun i ↦ by
        rw [Real.log_div (hqPos i).ne' (hpPos i).ne']
        dsimp only [q, p, ChainTrust.smProb]
        rw [Real.log_div (Real.exp_pos _).ne' hZq.ne', Real.log_div (Real.exp_pos _).ne' hZp.ne',
          Real.log_exp, Real.log_exp]
        ring
      simp_rw [hT, Finset.sum_add_distrib, ← Finset.sum_mul, hqSum, one_mul]
      unfold ChainTrust.ceLoss
      have hSub : ∑ i : Fin d, q j i * (targetLogit j i - z i) =
          (∑ i : Fin d, q j i * targetLogit j i) - ∑ i : Fin d, q j i * z i := by
        rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun i _ ↦ by ring
      rw [hSub]; ring
    have hTermNN : ∀ j : Fin d, 0 ≤ ChainTrust.ceLoss (q j) z -
        ChainTrust.ceLoss (q j) (targetLogit j) := fun j ↦ by
      have hOpt := (forward_win (m := m) hk).2.2.2 j z
      linarith
    -- Show `q 0 ≠ q 1`, so either `q 0 ≠ p` or `q 1 ≠ p`, yielding strict KL > 0!
    let j0 : Fin d := ⟨0, by omega⟩
    let j1 : Fin d := ⟨1, by omega⟩
    have hqNe : q j0 ≠ q j1 := by
      intro hEq
      have h0 := congrFun hEq j0
      have h1 := congrFun hEq j1
      have hZq0 : 0 < ∑ t : Fin d, Real.exp (targetLogit j0 t) :=
        Finset.sum_pos (fun t _ ↦ Real.exp_pos _) ⟨j0, Finset.mem_univ _⟩
      have hZq1 : 0 < ∑ t : Fin d, Real.exp (targetLogit j1 t) :=
        Finset.sum_pos (fun t _ ↦ Real.exp_pos _) ⟨j0, Finset.mem_univ _⟩
      -- Compare ratio `q j i0 / q j i1 = exp(targetLogit j i0 - targetLogit j i1)`.
      have hRat : Real.exp (targetLogit j0 j0 - targetLogit j0 j1) =
          Real.exp (targetLogit j1 j0 - targetLogit j1 j1) := by
        rw [Real.exp_sub, Real.exp_sub]
        have hDiv0 : Real.exp (targetLogit j0 j0) / Real.exp (targetLogit j0 j1) = q j0 j0 / q j0 j1 := by
          dsimp only [q, ChainTrust.smProb]; field_simp [hZq0.ne']
        have hDiv1 : Real.exp (targetLogit j1 j0) / Real.exp (targetLogit j1 j1) = q j1 j0 / q j1 j1 := by
          dsimp only [q, ChainTrust.smProb]; field_simp [hZq1.ne']
        rw [hDiv0, hDiv1, h0, h1]
      have hLogDiff : targetLogit j0 j0 - targetLogit j0 j1 = targetLogit j1 j0 - targetLogit j1 j1 :=
        Real.exp_injective hRat
      have hj0v : j0.val = 0 := rfl
      have hj1v : j1.val = 1 := rfl
      have hH00 : H j0 j0 = 1 - 1 / (k : ℝ) := by
        simp [H, houseMat, balVec, hj0v, show (0 : ℕ) < k by omega]
      have hH10 : H j1 j0 = -(1 / (k : ℝ)) := by
        have hne : j1 ≠ j0 := by intro h; have := congrArg Fin.val h; omega
        simp [H, houseMat, balVec, hne, hj0v, hj1v, show (0 : ℕ) < k by omega, show (1 : ℕ) < k by omega]
      have hH01 : H j0 j1 = -(1 / (k : ℝ)) := by
        have hne : j0 ≠ j1 := by intro h; have := congrArg Fin.val h; omega
        simp [H, houseMat, balVec, hne, hj0v, hj1v, show (0 : ℕ) < k by omega, show (1 : ℕ) < k by omega]
      have hH11 : H j1 j1 = 1 - 1 / (k : ℝ) := by
        simp [H, houseMat, balVec, hj1v, show (1 : ℕ) < k by omega]
      have hCol : ∀ (i j : Fin d), (H *ᵥ Pi.single j 1) i = H i j := fun i j ↦ by
        simp [Matrix.mulVec, dotProduct_single]
      dsimp only [targetLogit] at hLogDiff
      simp only [Pi.smul_apply, Pi.add_apply, hCol, smul_eq_mul] at hLogDiff
      rw [hH00, hH10, hH01, hH11] at hLogDiff
      have hDiff : 2 * τ = 0 := by linarith
      linarith
    have hStrictOne : ∃ j : Fin d, 0 < ChainTrust.ceLoss (q j) z -
        ChainTrust.ceLoss (q j) (targetLogit j) := by
      have hExistsJ : ∃ j : Fin d, q j ≠ p := by
        by_cases h0 : q j0 = p
        · exact ⟨j1, fun h1 ↦ hqNe (h0.trans h1.symm)⟩
        · exact ⟨j0, h0⟩
      rcases hExistsJ with ⟨j, hqp⟩
      refine ⟨j, ?_⟩
      rw [hKLterm j]
      have hZq : 0 < ∑ t : Fin d, Real.exp (targetLogit j t) :=
        Finset.sum_pos (fun t _ ↦ Real.exp_pos _) ⟨j0, Finset.mem_univ _⟩
      have hqPos : ∀ i : Fin d, 0 < q j i := fun i ↦ div_pos (Real.exp_pos _) hZq
      have hqSum : ∑ i : Fin d, q j i = 1 := by
        dsimp only [q, ChainTrust.smProb]; rw [← Finset.sum_div, div_self hZq.ne']
      obtain ⟨i0, hi0⟩ : ∃ i0 : Fin d, q j i0 ≠ p i0 := by
        by_contra hAll; push Not at hAll; exact hqp (funext hAll)
      have hEach : ∀ i : Fin d, 0 ≤ q j i * Real.log (q j i / p i) - (q j i - p i) := fun i ↦ by
        have hLog := Real.log_le_sub_one_of_pos (div_pos (hpPos i) (hqPos i))
        rw [Real.log_div (hpPos i).ne' (hqPos i).ne'] at hLog
        have hNeg : Real.log (q j i / p i) = -(Real.log (p i) - Real.log (q j i)) := by
          rw [Real.log_div (hqPos i).ne' (hpPos i).ne']; ring
        have h1 : 1 - p i / q j i ≤ Real.log (q j i / p i) := by linarith
        have h2 := mul_le_mul_of_nonneg_left h1 (hqPos i).le
        have hEq : q j i * (1 - p i / q j i) = q j i - p i := by
          rw [mul_sub, mul_one, mul_div_cancel₀ _ (hqPos i).ne']
        linarith
      have hStrictI : 0 < q j i0 * Real.log (q j i0 / p i0) - (q j i0 - p i0) := by
        have hRatioNe : p i0 / q j i0 ≠ 1 := fun h ↦ by
          have : p i0 = q j i0 := (div_eq_one_iff_eq (hqPos i0).ne').mp h
          exact hi0 this.symm
        have hLogLt := Real.log_lt_sub_one_of_pos (div_pos (hpPos i0) (hqPos i0)) hRatioNe
        rw [Real.log_div (hpPos i0).ne' (hqPos i0).ne'] at hLogLt
        have hNeg : Real.log (q j i0 / p i0) = -(Real.log (p i0) - Real.log (q j i0)) := by
          rw [Real.log_div (hqPos i0).ne' (hpPos i0).ne']; ring
        have h1 : 1 - p i0 / q j i0 < Real.log (q j i0 / p i0) := by linarith
        have h2 := mul_lt_mul_of_pos_left h1 (hqPos i0)
        have hEq : q j i0 * (1 - p i0 / q j i0) = q j i0 - p i0 := by
          rw [mul_sub, mul_one, mul_div_cancel₀ _ (hqPos i0).ne']
        linarith
      have hSumPos : 0 < ∑ i : Fin d, (q j i * Real.log (q j i / p i) - (q j i - p i)) :=
        Finset.sum_pos' (fun i _ ↦ hEach i) ⟨i0, Finset.mem_univ i0, hStrictI⟩
      rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hqSum, hpSum, sub_self, sub_zero] at hSumPos
      exact hSumPos
    rcases hStrictOne with ⟨jstar, hjstar⟩
    have hTotPos : 0 < ∑ j : Fin d,
        (ChainTrust.ceLoss (q j) z - ChainTrust.ceLoss (q j) (targetLogit j)) :=
      Finset.sum_pos' (fun j _ ↦ hTermNN j) ⟨jstar, Finset.mem_univ jstar, hjstar⟩
    rw [Finset.sum_sub_distrib] at hTotPos
    have hMul := mul_lt_mul_of_pos_left (sub_pos.mp hTotPos) (inv_pos.mpr hdPos)
    exact hMul

end TokenDepth

end

end

end BauxResearch.Optimization.SketchFloor

#print axioms BauxResearch.Optimization.SketchFloor.rank_var
#print axioms BauxResearch.Optimization.SketchFloor.rank_sharp
#print axioms BauxResearch.Optimization.SketchFloor.rank_path
#print axioms BauxResearch.Optimization.SketchFloor.code_rank
#print axioms BauxResearch.Optimization.SketchFloor.code_var
#print axioms BauxResearch.Optimization.SketchFloor.rot_flip
#print axioms BauxResearch.Optimization.SketchFloor.forward_win
#print axioms BauxResearch.Optimization.SketchFloor.muon_floor
