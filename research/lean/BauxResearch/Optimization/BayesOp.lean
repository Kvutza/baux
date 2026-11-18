module

public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.Dimension.RankNullity
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic

/-!
# Bayesian Operator Expectation Propagation (BO-EP)

Formalizes the mathematical core of strictly derivative-free, finite-difference-free,
transpose-free Bayesian Operator Expectation Propagation across executable forward DAGs:

1. **Exact Input–Output Coupling Barrier (`reflect_invol`, `reflect_inner`, `couple_wall`,
   `couple_gap`):**
   Proves via Householder reflection in any finite-dimensional real inner-product space `E` that
   even an infinite-bandwidth vector black-box oracle `r : E → Y` cannot distinguish reflected
   minima after `k < finrank ℝ E` queries if the hypothesis class is `O(E)`-invariant, pinpointing
   why operator-graph trace observability is necessary to beat first-order pretraining.
2. **Subsampled Bayesian Operator Identification (`op_exact`, `op_ridge`, `op_align`,
   `op_drift`):**
   Proves exact noiseless dual recovery `Gxi * (X * (W * X)ᵀ) = Wᵀ` from `(X, W X)` pairs
   without reading `Wᵀ` or taking derivatives, derives the exact ridge-shrinkage error identity
   `What - Wᵀ = -λ (Sinv * Wᵀ)` for arbitrary rank-deficient `X`, proves positive pullback
   alignment `(Wᵀ r) ⬝ᵥ (What r) = ‖G u‖² + λ ‖Xᵀ u‖² ≥ 0`, and proves the exact drifting-operator
   forgetting identity separating staleness from ridge shrinkage.
3. **Conditional Quantile-Cell Bayesian Inversion (`cell_blind`, `cell_id`, `cell_err`,
   `cell_unblind`, `cell_gen`):**
   Exhibits unconditional global linear blindness on symmetric bilinear gates (`cell_blind`),
   proves the exact cell-conditional bilinear regression identity and cell-width error bound
   `(|β_hat - b̄|)² * V_a ≤ h² * ∑ a_t²`, proves exact unblinding on balanced gates
   (`cell_unblind`), and proves `O(h_a)` slope recovery on arbitrary locally quadratic-bounded
   1-D nonlinear black boxes (`cell_gen`) with zero derivatives and zero finite differences.
4. **Residual-Stream Depth Stability (`res_chain`, `res_bound`, `res_fail`):**
   Proves exact `L`-layer operator-product perturbation telescoping, proves depth-independent
   error control `c * ε * exp c` under `O(c / L)` residual-branch scaling, and gives an explicit
   unscaled counterexample (`res_fail`) where error compounds geometrically without skip scaling.
5. **Natural-Precision Pólya–Gamma Readout & Streaming Cross-Chunk Credit (`nat_step`, `nat_pos`,
   `nat_bal`, `chunk_exact`, `chunk_fact`, `chunk_drop`):**
   Proves exact Pólya–Gamma secant calibration `pgPrec ψ * ψ = sigm ψ - 1/2`, proves strict
   bounds `0 < pgPrec ψ ≤ 1/4`, proves exact visit-count invariance of natural-precision readout,
   proves exact causal intra-chunk + cross-chunk value credit decomposition and `O(|U|)` compact
   summary factorization in reverse chunk order, and gives a 2-chunk counterexample showing
   intra-chunk truncation drops 100% of cross-chunk signal.
-/

namespace BauxResearch.Optimization.BayesOp

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators RealInnerProductSpace

/-! ### 1. Exact Input–Output Coupling Barrier -/

section CouplingBarrier

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Householder reflection across the hyperplane orthogonal to `u`. -/
def reflect (u x : E) : E :=
  x - (2 * ⟪u, x⟫) • u

/-- Exact involution of `reflect u` for every unit vector `u`. -/
theorem reflect_invol (u x : E) (hu : ‖u‖ = 1) :
    reflect u (reflect u x) = x := by
  have hu2 : ⟪u, u⟫ = 1 := by
    rw [real_inner_self_eq_norm_sq, hu]
    norm_num
  have hInner : ⟪u, reflect u x⟫ = -⟪u, x⟫ := by
    simp only [reflect, inner_sub_right, real_inner_smul_right, hu2]
    ring
  rw [reflect, hInner]
  simp only [reflect, sub_sub, ← add_smul]
  have hZero : 2 * ⟪u, x⟫ + 2 * -⟪u, x⟫ = 0 := by ring
  rw [hZero, zero_smul, sub_zero]

/-- Exact orthogonality of `reflect u` for every unit vector `u`. -/
theorem reflect_inner (u x y : E) (hu : ‖u‖ = 1) :
    ⟪reflect u x, reflect u y⟫ = ⟪x, y⟫ := by
  have hu2 : ⟪u, u⟫ = 1 := by
    rw [real_inner_self_eq_norm_sq, hu]
    norm_num
  simp only [reflect, inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
    hu2]
  have hSym : ⟪x, u⟫ = ⟪u, x⟫ := real_inner_comm u x
  rw [hSym]
  ring

/-- Input–output coupling barrier: for any `k < finrank ℝ E` queries `θ : Fin k → E` and any
output type `Y` (even infinite-dimensional), there exists a unit `u` orthogonal to all queries
such that `r ∘ reflect u` agrees identically with `r` on every query while flipping `u`. -/
theorem couple_wall [FiniteDimensional ℝ E] {k : ℕ} (θ : Fin k → E)
    (hk : k < Module.finrank ℝ E) :
    ∃ u : E, ‖u‖ = 1 ∧ (∀ i : Fin k, ⟪u, θ i⟫ = 0) ∧
      (∀ {Y : Type*} (r : E → Y) (i : Fin k), r (reflect u (θ i)) = r (θ i)) ∧
      (∀ x : E, ⟪u, reflect u x⟫ = -⟪u, x⟫) ∧
      (∀ x : E, ‖reflect u x - x‖ = 2 * |⟪u, x⟫|) := by
  let L : E →ₗ[ℝ] (Fin k → ℝ) :=
    { toFun := fun v i ↦ ⟪v, θ i⟫
      map_add' := fun v w ↦ by
        funext i
        exact inner_add_left v w (θ i)
      map_smul' := fun c v ↦ by
        funext i
        exact real_inner_smul_left v (θ i) c }
  have hRank : Module.finrank ℝ (LinearMap.range L) + Module.finrank ℝ (LinearMap.ker L) =
      Module.finrank ℝ E := LinearMap.finrank_range_add_finrank_ker L
  have hRange : Module.finrank ℝ (LinearMap.range L) ≤ k := by
    calc
      Module.finrank ℝ (LinearMap.range L) ≤ Module.finrank ℝ (Fin k → ℝ) :=
        Submodule.finrank_le _
      _ = k := Module.finrank_fin_fun ℝ
  have hKerPos : 0 < Module.finrank ℝ (LinearMap.ker L) := by omega
  have hKerNe : LinearMap.ker L ≠ ⊥ := by
    intro hBot
    rw [hBot, finrank_bot] at hKerPos
    exact Nat.lt_irrefl 0 hKerPos
  obtain ⟨w, hwMem, hwNe⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hKerNe
  have hwNorm : 0 < ‖w‖ := norm_pos_iff.mpr hwNe
  let u : E := (‖w‖)⁻¹ • w
  have huNorm : ‖u‖ = 1 := by
    simp only [u, norm_smul, Real.norm_eq_abs, abs_inv, abs_of_pos hwNorm]
    field_simp [hwNorm.ne']
  have huOrth : ∀ i : Fin k, ⟪u, θ i⟫ = 0 := by
    intro i
    have hwi : ⟪w, θ i⟫ = 0 := congrFun (LinearMap.mem_ker.mp hwMem) i
    simp only [u, real_inner_smul_left, hwi, mul_zero]
  have hu2 : ⟪u, u⟫ = 1 := by
    rw [real_inner_self_eq_norm_sq, huNorm]
    norm_num
  refine ⟨u, huNorm, huOrth, ?_, ?_, ?_⟩
  · intro Y r i
    simp [reflect, huOrth i]
  · intro x
    simp only [reflect, inner_sub_right, real_inner_smul_right, hu2]
    ring
  · intro x
    have hDiff : reflect u x - x = (-(2 * ⟪u, x⟫)) • u := by
      simp only [reflect, neg_smul]
      abel
    rw [hDiff, norm_smul, huNorm, mul_one, Real.norm_eq_abs, abs_neg, abs_mul,
      abs_of_pos (by norm_num : (0 : ℝ) < 2)]

/-- Exact minimax quadratic separation between `x*` and its query-indistinguishable reflection
`reflect u x*`: every `q` suffers squared error at least `⟪u, x*⟫²` on one of the two. -/
theorem couple_gap (u xStar q : E) (hu : ‖u‖ = 1) :
    2 * ⟪u, xStar⟫ ^ 2 ≤ ‖q - xStar‖ ^ 2 + ‖q - reflect u xStar‖ ^ 2 := by
  have hDiff : reflect u xStar - xStar = (-(2 * ⟪u, xStar⟫)) • u := by
    simp only [reflect, neg_smul]
    abel
  have hNormSq : ‖reflect u xStar - xStar‖ ^ 2 = 4 * ⟪u, xStar⟫ ^ 2 := by
    rw [hDiff, norm_smul, hu, mul_one, Real.norm_eq_abs, abs_neg, sq_abs]
    ring
  have hSplit : (q - xStar) - (q - reflect u xStar) = reflect u xStar - xStar := by abel
  have hPara := parallelogram_law_with_norm ℝ (q - xStar) (q - reflect u xStar)
  rw [hSplit] at hPara
  have hSq1 : ‖(q - xStar) + (q - reflect u xStar)‖ ^ 2 ≥ 0 := sq_nonneg _
  nlinarith [hPara, hNormSq, hSq1]

end CouplingBarrier

/-! ### 2. Subsampled Bayesian Operator Identification -/

section OperatorId

/-- Exact noiseless Bayesian dual recovery: if `X * Xᵀ` is invertible (`Gxi * (X * Xᵀ) = 1`),
then `Gxi * (X * (W * X)ᵀ) = Wᵀ` identically without reading `Wᵀ` or taking derivatives. -/
theorem op_exact {m n s : Type*} [Fintype m] [Fintype n] [Fintype s] [DecidableEq n]
    (W : Matrix m n ℝ) (X : Matrix n s ℝ) (Gxi : Matrix n n ℝ)
    (hInv : Gxi * (X * Xᵀ) = 1) :
    Gxi * (X * (W * X)ᵀ) = Wᵀ := by
  rw [Matrix.transpose_mul]
  calc
    Gxi * (X * (Xᵀ * Wᵀ)) = (Gxi * (X * Xᵀ)) * Wᵀ := by simp only [Matrix.mul_assoc]
    _ = Wᵀ := by rw [hInv, Matrix.one_mul]

/-- Exact ridge-shrinkage error identity for arbitrary (possibly rank-deficient) `X`:
for any `Sinv` with `Sinv * (X * Xᵀ + λ I) = I`, `What - Wᵀ = -λ (Sinv * Wᵀ)`. -/
theorem op_ridge {m n s : Type*} [Fintype m] [Fintype n] [Fintype s] [DecidableEq n]
    (W : Matrix m n ℝ) (X : Matrix n s ℝ) (Sinv : Matrix n n ℝ) (lam : ℝ)
    (hSinv : Sinv * (X * Xᵀ + lam • (1 : Matrix n n ℝ)) = 1) :
    Sinv * (X * (W * X)ᵀ) - Wᵀ = -(lam • (Sinv * Wᵀ)) := by
  have hMul : Sinv * (X * Xᵀ) = 1 - lam • Sinv := by
    have hExp : Sinv * (X * Xᵀ) + lam • Sinv = 1 := by
      simpa [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one] using hSinv
    calc
      Sinv * (X * Xᵀ) = (Sinv * (X * Xᵀ) + lam • Sinv) - lam • Sinv := by abel
      _ = 1 - lam • Sinv := by rw [hExp]
  calc
    Sinv * (X * (W * X)ᵀ) - Wᵀ
        = (Sinv * (X * Xᵀ)) * Wᵀ - Wᵀ := by
          rw [Matrix.transpose_mul]
          simp only [Matrix.mul_assoc]
    _ = (1 - lam • Sinv) * Wᵀ - Wᵀ := by rw [hMul]
    _ = (Wᵀ - lam • (Sinv * Wᵀ)) - Wᵀ := by
          rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul]
    _ = -(lam • (Sinv * Wᵀ)) := by abel

/-- Exact unconditional positive alignment of Bayesian operator identification with the true
pullback `Wᵀ r`: letting `G = X * Xᵀ` and `u = Sinv *ᵥ (Wᵀ *ᵥ r)`,
`(Wᵀ r) ⬝ᵥ (What r) = ‖G u‖² + λ ‖Xᵀ u‖² ≥ 0` for all `W`, `X`, `r`, and `λ ≥ 0`. -/
theorem op_align {m n s : Type*} [Fintype m] [Fintype n] [Fintype s] [DecidableEq n]
    (W : Matrix m n ℝ) (X : Matrix n s ℝ) (Sinv : Matrix n n ℝ) (lam : ℝ) (r : m → ℝ)
    (hLam : 0 ≤ lam)
    (hSinv : Sinv * (X * Xᵀ + lam • (1 : Matrix n n ℝ)) = 1) :
    let G : Matrix n n ℝ := X * Xᵀ
    let u : n → ℝ := Sinv *ᵥ (Wᵀ *ᵥ r)
    (Wᵀ *ᵥ r) ⬝ᵥ ((Sinv * (X * (W * X)ᵀ)) *ᵥ r) =
      (G *ᵥ u) ⬝ᵥ (G *ᵥ u) + lam * ((Xᵀ *ᵥ u) ⬝ᵥ (Xᵀ *ᵥ u)) ∧
    0 ≤ (Wᵀ *ᵥ r) ⬝ᵥ ((Sinv * (X * (W * X)ᵀ)) *ᵥ r) := by
  intro G u
  set S : Matrix n n ℝ := G + lam • (1 : Matrix n n ℝ)
  have hRight : S * Sinv = 1 := mul_eq_one_comm.mp hSinv
  have hCommSG : S * G = G * S := by
    simp only [S, Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, Matrix.mul_one]
  have hComm : Sinv * G = G * Sinv := by
    calc
      Sinv * G = Sinv * G * (S * Sinv) := by rw [hRight, Matrix.mul_one]
      _ = Sinv * (G * S) * Sinv := by simp only [Matrix.mul_assoc]
      _ = Sinv * (S * G) * Sinv := by rw [hCommSG]
      _ = (Sinv * S) * G * Sinv := by simp only [Matrix.mul_assoc]
      _ = G * Sinv := by rw [hSinv, Matrix.one_mul]
  have hRecon : S *ᵥ u = Wᵀ *ᵥ r := by
    dsimp only [u]
    rw [Matrix.mulVec_mulVec, hRight, Matrix.one_mulVec]
  have hSplit : Wᵀ *ᵥ r = G *ᵥ u + lam • u := by
    rw [← hRecon]
    simp only [S, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
  have hEst : (Sinv * (X * (W * X)ᵀ)) *ᵥ r = G *ᵥ u := by
    calc
      (Sinv * (X * (W * X)ᵀ)) *ᵥ r
          = ((Sinv * G) * Wᵀ) *ᵥ r := by
            rw [Matrix.transpose_mul]
            simp only [G, Matrix.mul_assoc]
      _ = ((G * Sinv) * Wᵀ) *ᵥ r := by rw [hComm]
      _ = G *ᵥ u := by
            dsimp only [u]
            rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
  have hQuad : u ⬝ᵥ (G *ᵥ u) = (Xᵀ *ᵥ u) ⬝ᵥ (Xᵀ *ᵥ u) := by
    calc
      u ⬝ᵥ (G *ᵥ u) = u ⬝ᵥ (X *ᵥ (Xᵀ *ᵥ u)) := by
        simp only [G, Matrix.mulVec_mulVec]
      _ = (u ᵥ* X) ⬝ᵥ (Xᵀ *ᵥ u) := Matrix.dotProduct_mulVec u X (Xᵀ *ᵥ u)
      _ = (Xᵀ *ᵥ u) ⬝ᵥ (Xᵀ *ᵥ u) := by rw [Matrix.mulVec_transpose]
  have hEq : (Wᵀ *ᵥ r) ⬝ᵥ ((Sinv * (X * (W * X)ᵀ)) *ᵥ r) =
      (G *ᵥ u) ⬝ᵥ (G *ᵥ u) + lam * ((Xᵀ *ᵥ u) ⬝ᵥ (Xᵀ *ᵥ u)) := by
    rw [hEst, hSplit, add_dotProduct, smul_dotProduct, smul_eq_mul, hQuad]
  refine ⟨hEq, ?_⟩
  rw [hEq]
  have h1 : 0 ≤ (G *ᵥ u) ⬝ᵥ (G *ᵥ u) := by
    simp only [dotProduct]
    exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg _
  have h2 : 0 ≤ (Xᵀ *ᵥ u) ⬝ᵥ (Xᵀ *ᵥ u) := by
    simp only [dotProduct]
    exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg _
  nlinarith

/-- Exact drifting-operator forgetting identity: when streaming moments mix a previous operator
`W₀` (weight `ρ`) with `W₁` under ridge `λ`, the error splits cleanly into staleness drift
`ρ S⁻¹ G₀ (W₀ - W₁)ᵀ` minus ridge shrinkage `λ S⁻¹ W₁ᵀ`. -/
theorem op_drift {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]
    (W₀ W₁ : Matrix m n ℝ) (G₀ G₁ Sinv : Matrix n n ℝ) (rho lam : ℝ)
    (hSinv : Sinv * (rho • G₀ + G₁ + lam • (1 : Matrix n n ℝ)) = 1) :
    Sinv * (rho • (G₀ * W₀ᵀ) + G₁ * W₁ᵀ) - W₁ᵀ =
      Sinv * (rho • (G₀ * (W₀ - W₁)ᵀ) - lam • W₁ᵀ) := by
  have hId : W₁ᵀ = Sinv * ((rho • G₀ + G₁ + lam • (1 : Matrix n n ℝ)) * W₁ᵀ) := by
    rw [← Matrix.mul_assoc, hSinv, Matrix.one_mul]
  calc
    Sinv * (rho • (G₀ * W₀ᵀ) + G₁ * W₁ᵀ) - W₁ᵀ
        = Sinv * (rho • (G₀ * W₀ᵀ) + G₁ * W₁ᵀ) -
            Sinv * ((rho • G₀ + G₁ + lam • (1 : Matrix n n ℝ)) * W₁ᵀ) := by
          nth_rw 2 [hId]
    _ = Sinv * ((rho • (G₀ * W₀ᵀ) + G₁ * W₁ᵀ) -
            (rho • G₀ + G₁ + lam • (1 : Matrix n n ℝ)) * W₁ᵀ) :=
          (Matrix.mul_sub _ _ _).symm
    _ = Sinv * (rho • (G₀ * (W₀ - W₁)ᵀ) - lam • W₁ᵀ) := by
          congr 1
          simp only [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.transpose_sub,
            Matrix.mul_sub, smul_sub]
          abel

end OperatorId

/-! ### 3. Conditional Quantile-Cell Bayesian Inversion (Unblinding Bilinear Gates) -/

section CellInversion

/-- Empirical cell average over a finite index set `S`. -/
def cellMean {ι : Type*} (S : Finset ι) (x : ι → ℝ) : ℝ :=
  (∑ t ∈ S, x t) / (S.card : ℝ)

/-- Derivative-free empirical regression slope of `z` on `a` inside cell `S`. -/
def cellSlope {ι : Type*} (S : Finset ι) (a z : ι → ℝ) : ℝ :=
  (∑ t ∈ S, (a t - cellMean S a) * (z t - cellMean S z)) /
    (∑ t ∈ S, (a t - cellMean S a) ^ 2)

private lemma sum_centered {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (a : ι → ℝ) :
    ∑ t ∈ S, (a t - cellMean S a) = 0 := by
  have hCard : (S.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr hS)
  simp only [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, cellMean]
  field_simp [hCard]
  ring

/-- Gate 2 structural necessity: on a balanced symmetric gate `b ∈ {-b₀, +b₀}` over `a ∈ {-1, 1}`,
global unconditional covariance `∑ a * (a * b)` is identically zero. -/
theorem cell_blind (b₀ : ℝ) :
    let a : Fin 4 → ℝ := ![-1, 1, -1, 1]
    let b : Fin 4 → ℝ := ![-b₀, -b₀, b₀, b₀]
    let z : Fin 4 → ℝ := fun t ↦ a t * b t
    cellSlope Finset.univ a z = 0 := by
  intro a b z
  have hMeanA : cellMean (Finset.univ : Finset (Fin 4)) a = 0 := by
    simp [cellMean, a, Fin.sum_univ_four]
  have hMeanZ : cellMean (Finset.univ : Finset (Fin 4)) z = 0 := by
    simp [cellMean, z, a, b, Fin.sum_univ_four]
  simp [cellSlope, hMeanA, hMeanZ, z, a, b, Fin.sum_univ_four]

/-- Exact algebraic decomposition of the bilinear gate cross-moment inside any cell `S` around
cell center `bBar`:
`∑ (a_t - ā)(a_t b_t - z̄) = bBar * ∑ (a_t - ā)² + ∑ (a_t - ā) a_t (b_t - bBar)`. -/
theorem cell_id {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (a b : ι → ℝ) (bBar : ℝ) :
    let z : ι → ℝ := fun t ↦ a t * b t
    ∑ t ∈ S, (a t - cellMean S a) * (z t - cellMean S z) =
      bBar * (∑ t ∈ S, (a t - cellMean S a) ^ 2) +
        ∑ t ∈ S, (a t - cellMean S a) * a t * (b t - bBar) := by
  intro z
  set aBar := cellMean S a
  set zBar := cellMean S z
  have hZero : ∑ t ∈ S, (a t - aBar) = 0 := sum_centered S hS a
  have hDropZ : ∑ t ∈ S, (a t - aBar) * zBar = 0 := by
    rw [← Finset.sum_mul, hZero, zero_mul]
  have hDropA : ∑ t ∈ S, (a t - aBar) * (aBar * bBar) = 0 := by
    rw [← Finset.sum_mul, hZero, zero_mul]
  have hTerm : ∀ t ∈ S,
      (a t - aBar) * (z t - zBar) =
        bBar * (a t - aBar) ^ 2 + (a t - aBar) * a t * (b t - bBar) +
          (a t - aBar) * (aBar * bBar) - (a t - aBar) * zBar := by
    intro t _
    simp only [z]
    ring
  rw [Finset.sum_congr rfl hTerm]
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hDropZ, hDropA,
    add_zero, sub_zero]

/-- Exact Cauchy–Schwarz cell-width error bound for bilinear gate inversion:
if `|b_t - bBar| ≤ h` on cell `S` with positive `a`-variance `V_a = ∑ (a_t - ā)² > 0`, then
`(cellSlope S a (a * b) - bBar)² * V_a ≤ h² * ∑ a_t²`. -/
theorem cell_err {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (a b : ι → ℝ) (bBar h : ℝ)
    (hh : 0 ≤ h) (hCell : ∀ t ∈ S, |b t - bBar| ≤ h)
    (hVar : 0 < ∑ t ∈ S, (a t - cellMean S a) ^ 2) :
    (cellSlope S a (fun t ↦ a t * b t) - bBar) ^ 2 *
        (∑ t ∈ S, (a t - cellMean S a) ^ 2) ≤
      h ^ 2 * ∑ t ∈ S, a t ^ 2 := by
  set V := ∑ t ∈ S, (a t - cellMean S a) ^ 2
  set E := ∑ t ∈ S, (a t - cellMean S a) * a t * (b t - bBar)
  have hDiff : cellSlope S a (fun t ↦ a t * b t) - bBar = E / V := by
    unfold cellSlope
    rw [cell_id S hS a b bBar]
    change (bBar * V + E) / V - bBar = E / V
    field_simp [hVar.ne']
    ring
  rw [hDiff]
  have hCS : E ^ 2 ≤ V * ∑ t ∈ S, (a t * (b t - bBar)) ^ 2 := by
    have hRaw := Finset.sum_mul_sq_le_sq_mul_sq S
      (fun t ↦ a t - cellMean S a) (fun t ↦ a t * (b t - bBar))
    have hRewrite : ∑ t ∈ S, (a t - cellMean S a) * (a t * (b t - bBar)) = E := by
      refine Finset.sum_congr rfl fun t _ ↦ by ring
    rwa [hRewrite] at hRaw
  have hBnd : ∑ t ∈ S, (a t * (b t - bBar)) ^ 2 ≤ h ^ 2 * ∑ t ∈ S, a t ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun t ht ↦ ?_
    have hAbs : (b t - bBar) ^ 2 ≤ h ^ 2 := by
      have h1 : |b t - bBar| ^ 2 ≤ h ^ 2 := by
        nlinarith [abs_nonneg (b t - bBar), hCell t ht]
      simpa [sq_abs] using h1
    have hMul : a t ^ 2 * (b t - bBar) ^ 2 ≤ a t ^ 2 * h ^ 2 :=
      mul_le_mul_of_nonneg_left hAbs (sq_nonneg _)
    nlinarith [hMul]
  have hESq : E ^ 2 ≤ V * (h ^ 2 * ∑ t ∈ S, a t ^ 2) :=
    le_trans hCS (mul_le_mul_of_nonneg_left hBnd hVar.le)
  have hLhs : (E / V) ^ 2 * V = E ^ 2 / V := by
    field_simp [hVar.ne']
  rw [hLhs, div_le_iff₀ hVar]
  linarith

/-- Exact unblinding witness on the balanced gate from `cell_blind`: splitting into the two
`b`-quantile cells `{0, 1}` and `{2, 3}` recovers exact slopes `-b₀` and `+b₀` with zero
derivatives and zero finite differences. -/
theorem cell_unblind (b₀ : ℝ) :
    let a : Fin 4 → ℝ := ![-1, 1, -1, 1]
    let b : Fin 4 → ℝ := ![-b₀, -b₀, b₀, b₀]
    let z : Fin 4 → ℝ := fun t ↦ a t * b t
    let Sneg : Finset (Fin 4) := {0, 1}
    let Spos : Finset (Fin 4) := {2, 3}
    cellSlope Sneg a z = -b₀ ∧ cellSlope Spos a z = b₀ := by
  intro a b z Sneg Spos
  constructor
  · have hMA : cellMean Sneg a = 0 := by
      simp [cellMean, Sneg, a]
    have hMZ : cellMean Sneg z = 0 := by
      simp [cellMean, Sneg, z, a, b]
    simp [cellSlope, Sneg, hMA, hMZ, z, a, b]
    ring
  · have hMA : cellMean Spos a = 0 := by
      simp [cellMean, Spos, a]
    have hMZ : cellMean Spos z = 0 := by
      simp [cellMean, Spos, z, a, b]
    simp [cellSlope, Spos, hMA, hMZ, z, a, b]
    ring

/-- General 1-D nonlinear black-box cell slope bound: for any `φ : ℝ → ℝ` with local quadratic
remainder `|φ(a_t) - (φ(ā) + m (a_t - ā))| ≤ (L₂ / 2) (a_t - ā)²` on cell `S` of half-width
`|a_t - ā| ≤ ha`, the empirical slope satisfies `|cellSlope S a (φ ∘ a) - m| ≤ (L₂ / 2) * ha`
with zero derivatives and zero finite differences. -/
theorem cell_gen {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (a : ι → ℝ) (φ : ℝ → ℝ)
    (m L₂ ha : ℝ) (hL₂ : 0 ≤ L₂)
    (hWidth : ∀ t ∈ S, |a t - cellMean S a| ≤ ha)
    (hQuad : ∀ t ∈ S,
      |φ (a t) - (φ (cellMean S a) + m * (a t - cellMean S a))| ≤
        (L₂ / 2) * (a t - cellMean S a) ^ 2)
    (hVar : 0 < ∑ t ∈ S, (a t - cellMean S a) ^ 2) :
    |cellSlope S a (fun t ↦ φ (a t)) - m| ≤ (L₂ / 2) * ha := by
  set aBar := cellMean S a
  set zBar := cellMean S (fun t ↦ φ (a t))
  set V := ∑ t ∈ S, (a t - aBar) ^ 2
  set e : ι → ℝ := fun t ↦ φ (a t) - (φ aBar + m * (a t - aBar))
  have hZero : ∑ t ∈ S, (a t - aBar) = 0 := sum_centered S hS a
  have hNum : ∑ t ∈ S, (a t - aBar) * (φ (a t) - zBar) =
      m * V + ∑ t ∈ S, (a t - aBar) * e t := by
    have hDrop : ∑ t ∈ S, (a t - aBar) * (φ aBar - zBar) = 0 := by
      rw [← Finset.sum_mul, hZero, zero_mul]
    have hTerm : ∀ t ∈ S,
        (a t - aBar) * (φ (a t) - zBar) =
          m * (a t - aBar) ^ 2 + (a t - aBar) * e t + (a t - aBar) * (φ aBar - zBar) := by
      intro t _
      simp only [e]
      ring
    rw [Finset.sum_congr rfl hTerm]
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum, hDrop, add_zero, V]
  have hDiff : cellSlope S a (fun t ↦ φ (a t)) - m = (∑ t ∈ S, (a t - aBar) * e t) / V := by
    unfold cellSlope
    rw [hNum]
    change (m * V + ∑ t ∈ S, (a t - aBar) * e t) / V - m = (∑ t ∈ S, (a t - aBar) * e t) / V
    field_simp [hVar.ne']
    ring
  rw [hDiff, abs_div, abs_of_pos hVar, div_le_iff₀ hVar]
  calc
    |∑ t ∈ S, (a t - aBar) * e t|
        ≤ ∑ t ∈ S, |(a t - aBar) * e t| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ t ∈ S, ((L₂ / 2) * ha) * (a t - aBar) ^ 2 := by
        refine Finset.sum_le_sum fun t ht ↦ ?_
        rw [abs_mul]
        have he := hQuad t ht
        have hw := hWidth t ht
        have hStep1 : |a t - aBar| * |e t| ≤ |a t - aBar| * ((L₂ / 2) * (a t - aBar) ^ 2) :=
          mul_le_mul_of_nonneg_left he (abs_nonneg _)
        have hStep2 : |a t - aBar| * ((L₂ / 2) * (a t - aBar) ^ 2) ≤
            ha * ((L₂ / 2) * (a t - aBar) ^ 2) :=
          mul_le_mul_of_nonneg_right hw (mul_nonneg (by linarith) (sq_nonneg _))
        linarith
    _ = ((L₂ / 2) * ha) * V := (Finset.mul_sum _ _ _).symm

end CellInversion

/-! ### 4. Residual-Stream Depth Stability Under Approximate Inverses -/

section DepthStability

/-- Ordered left product of a sequence of `L` linear operators `A 0, …, A (L - 1)`. -/
def matProd {d : Type*} [Fintype d] [DecidableEq d] :
    (L : ℕ) → (Fin L → Matrix d d ℝ) → Matrix d d ℝ
  | 0, _ => 1
  | L + 1, A => A (Fin.last L) * matProd L (fun i ↦ A i.castSucc)

/-- Exact Euclidean norm squared `v ⬝ᵥ v` for finite vectors. -/
private def sqNorm {d : Type*} [Fintype d] (v : d → ℝ) : ℝ :=
  v ⬝ᵥ v

private lemma sq_nonneg {d : Type*} [Fintype d] (v : d → ℝ) : 0 ≤ sqNorm v := by
  simp only [sqNorm, dotProduct]
  exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg _

private lemma sqrt_tri {d : Type*} [Fintype d] (u v : d → ℝ) :
    Real.sqrt (sqNorm (u + v)) ≤ Real.sqrt (sqNorm u) + Real.sqrt (sqNorm v) := by
  have hu : 0 ≤ sqNorm u := sq_nonneg u
  have hv : 0 ≤ sqNorm v := sq_nonneg v
  have hCS : (u ⬝ᵥ v) ^ 2 ≤ sqNorm u * sqNorm v := by
    simpa [sqNorm, dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v
  have hDot : u ⬝ᵥ v ≤ Real.sqrt (sqNorm u) * Real.sqrt (sqNorm v) := by
    have h1 : u ⬝ᵥ v ≤ Real.sqrt ((u ⬝ᵥ v) ^ 2) := by
      rw [Real.sqrt_sq_eq_abs]
      exact le_abs_self _
    have h2 : Real.sqrt ((u ⬝ᵥ v) ^ 2) ≤ Real.sqrt (sqNorm u * sqNorm v) :=
      Real.sqrt_le_sqrt hCS
    rw [Real.sqrt_mul hu] at h2
    exact le_trans h1 h2
  have hExp : sqNorm (u + v) = sqNorm u + 2 * (u ⬝ᵥ v) + sqNorm v := by
    simp only [sqNorm, add_dotProduct, dotProduct_add]
    rw [dotProduct_comm v u]
    ring
  have hSq : sqNorm (u + v) ≤ (Real.sqrt (sqNorm u) + Real.sqrt (sqNorm v)) ^ 2 := by
    have hR : (Real.sqrt (sqNorm u) + Real.sqrt (sqNorm v)) ^ 2 =
        sqNorm u + 2 * (Real.sqrt (sqNorm u) * Real.sqrt (sqNorm v)) + sqNorm v := by
      nlinarith [Real.sq_sqrt hu, Real.sq_sqrt hv]
    linarith
  calc
    Real.sqrt (sqNorm (u + v))
        ≤ Real.sqrt ((Real.sqrt (sqNorm u) + Real.sqrt (sqNorm v)) ^ 2) := Real.sqrt_le_sqrt hSq
    _ = Real.sqrt (sqNorm u) + Real.sqrt (sqNorm v) :=
        Real.sqrt_sq (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))

private lemma prod_growth {d : Type*} [Fintype d] [DecidableEq d]
    (L : ℕ) (A : Fin L → Matrix d d ℝ) (M : ℝ) (hM : 0 ≤ M)
    (hBound : ∀ i v,
      Real.sqrt ((A i *ᵥ v) ⬝ᵥ (A i *ᵥ v)) ≤ M * Real.sqrt (v ⬝ᵥ v))
    (v : d → ℝ) :
    Real.sqrt ((matProd L A *ᵥ v) ⬝ᵥ (matProd L A *ᵥ v)) ≤
      M ^ L * Real.sqrt (v ⬝ᵥ v) := by
  induction L with
  | zero =>
    simp [matProd]
  | succ k ih =>
    simp only [matProd]
    rw [← Matrix.mulVec_mulVec]
    have hStep := hBound (Fin.last k) (matProd k (fun i ↦ A i.castSucc) *ᵥ v)
    have hPrev := ih (fun i ↦ A i.castSucc) (fun i w ↦ hBound i.castSucc w)
    calc
      Real.sqrt ((A (Fin.last k) *ᵥ (matProd k (fun i ↦ A i.castSucc) *ᵥ v)) ⬝ᵥ
          (A (Fin.last k) *ᵥ (matProd k (fun i ↦ A i.castSucc) *ᵥ v)))
          ≤ M * Real.sqrt ((matProd k (fun i ↦ A i.castSucc) *ᵥ v) ⬝ᵥ
              (matProd k (fun i ↦ A i.castSucc) *ᵥ v)) := hStep
      _ ≤ M * (M ^ k * Real.sqrt (v ⬝ᵥ v)) := mul_le_mul_of_nonneg_left hPrev hM
      _ = M ^ (k + 1) * Real.sqrt (v ⬝ᵥ v) := by rw [pow_succ']; ring

/-- Exact `L`-layer operator-product perturbation telescoping bound:
if every layer satisfies `‖A_i v‖ ≤ M ‖v‖`, `‖B_i v‖ ≤ M ‖v‖`, and `‖(A_i - B_i) v‖ ≤ δ ‖v‖`,
then `‖(∏ A_i - ∏ B_i) v‖ ≤ L * δ * M^L * ‖v‖` for `M ≥ 1`. -/
theorem res_chain {d : Type*} [Fintype d] [DecidableEq d]
    (L : ℕ) (A B : Fin L → Matrix d d ℝ) (M δ : ℝ) (hM : 1 ≤ M) (hδ : 0 ≤ δ)
    (hA : ∀ i v, Real.sqrt ((A i *ᵥ v) ⬝ᵥ (A i *ᵥ v)) ≤ M * Real.sqrt (v ⬝ᵥ v))
    (hB : ∀ i v, Real.sqrt ((B i *ᵥ v) ⬝ᵥ (B i *ᵥ v)) ≤ M * Real.sqrt (v ⬝ᵥ v))
    (hDiff : ∀ i v, Real.sqrt (((A i - B i) *ᵥ v) ⬝ᵥ ((A i - B i) *ᵥ v)) ≤
      δ * Real.sqrt (v ⬝ᵥ v))
    (v : d → ℝ) :
    Real.sqrt (((matProd L A - matProd L B) *ᵥ v) ⬝ᵥ ((matProd L A - matProd L B) *ᵥ v)) ≤
      (L : ℝ) * δ * M ^ L * Real.sqrt (v ⬝ᵥ v) := by
  have hM0 : 0 ≤ M := by linarith
  induction L with
  | zero =>
    simp [matProd]
  | succ k ih =>
    let A' : Fin k → Matrix d d ℝ := fun i ↦ A i.castSucc
    let B' : Fin k → Matrix d d ℝ := fun i ↦ B i.castSucc
    let PA := matProd k A'
    let PB := matProd k B'
    have hSplit : (matProd (k + 1) A - matProd (k + 1) B) *ᵥ v =
        (A (Fin.last k) - B (Fin.last k)) *ᵥ (PA *ᵥ v) +
          B (Fin.last k) *ᵥ ((PA - PB) *ᵥ v) := by
      calc
        (matProd (k + 1) A - matProd (k + 1) B) *ᵥ v
            = A (Fin.last k) *ᵥ (PA *ᵥ v) - B (Fin.last k) *ᵥ (PB *ᵥ v) := by
              simp only [matProd, A', B', PA, PB, Matrix.sub_mulVec, ← Matrix.mulVec_mulVec]
        _ = (A (Fin.last k) - B (Fin.last k)) *ᵥ (PA *ᵥ v) +
              B (Fin.last k) *ᵥ ((PA - PB) *ᵥ v) := by
              simp only [Matrix.sub_mulVec, Matrix.mulVec_sub]
              abel
    have hTri : Real.sqrt (((matProd (k + 1) A - matProd (k + 1) B) *ᵥ v) ⬝ᵥ
        ((matProd (k + 1) A - matProd (k + 1) B) *ᵥ v)) ≤
        Real.sqrt (((A (Fin.last k) - B (Fin.last k)) *ᵥ (PA *ᵥ v)) ⬝ᵥ
          ((A (Fin.last k) - B (Fin.last k)) *ᵥ (PA *ᵥ v))) +
        Real.sqrt ((B (Fin.last k) *ᵥ ((PA - PB) *ᵥ v)) ⬝ᵥ
          (B (Fin.last k) *ᵥ ((PA - PB) *ᵥ v))) := by
      rw [hSplit]
      exact sqrt_tri _ _
    have hT1 : Real.sqrt (((A (Fin.last k) - B (Fin.last k)) *ᵥ (PA *ᵥ v)) ⬝ᵥ
        ((A (Fin.last k) - B (Fin.last k)) *ᵥ (PA *ᵥ v))) ≤
        δ * M ^ k * Real.sqrt (v ⬝ᵥ v) := by
      have h1 := hDiff (Fin.last k) (PA *ᵥ v)
      have h2 := prod_growth k A' M hM0 (fun i w ↦ hA i.castSucc w) v
      calc
        _ ≤ δ * Real.sqrt ((PA *ᵥ v) ⬝ᵥ (PA *ᵥ v)) := h1
        _ ≤ δ * (M ^ k * Real.sqrt (v ⬝ᵥ v)) := mul_le_mul_of_nonneg_left h2 hδ
        _ = δ * M ^ k * Real.sqrt (v ⬝ᵥ v) := by ring
    have hT2 : Real.sqrt ((B (Fin.last k) *ᵥ ((PA - PB) *ᵥ v)) ⬝ᵥ
        (B (Fin.last k) *ᵥ ((PA - PB) *ᵥ v))) ≤
        (k : ℝ) * δ * M ^ (k + 1) * Real.sqrt (v ⬝ᵥ v) := by
      have h1 := hB (Fin.last k) ((PA - PB) *ᵥ v)
      have h2 := ih A' B' (fun i w ↦ hA i.castSucc w) (fun i w ↦ hB i.castSucc w)
        (fun i w ↦ hDiff i.castSucc w)
      calc
        _ ≤ M * Real.sqrt (((PA - PB) *ᵥ v) ⬝ᵥ ((PA - PB) *ᵥ v)) := h1
        _ ≤ M * ((k : ℝ) * δ * M ^ k * Real.sqrt (v ⬝ᵥ v)) :=
              mul_le_mul_of_nonneg_left h2 hM0
        _ = (k : ℝ) * δ * M ^ (k + 1) * Real.sqrt (v ⬝ᵥ v) := by rw [pow_succ']; ring
    have hMk : M ^ k ≤ M ^ (k + 1) := by
      rw [pow_succ]
      nlinarith [pow_nonneg hM0 k]
    have hT1' : δ * M ^ k * Real.sqrt (v ⬝ᵥ v) ≤ δ * M ^ (k + 1) * Real.sqrt (v ⬝ᵥ v) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hMk hδ) (Real.sqrt_nonneg _)
    have hSum : δ * M ^ (k + 1) * Real.sqrt (v ⬝ᵥ v) +
        (k : ℝ) * δ * M ^ (k + 1) * Real.sqrt (v ⬝ᵥ v) =
        ((k + 1 : ℕ) : ℝ) * δ * M ^ (k + 1) * Real.sqrt (v ⬝ᵥ v) := by
      push_cast
      ring
    linarith

/-- Depth-independent stability under `O(c / L)` residual-branch scaling:
with `M = 1 + c / L` and per-layer branch approximation error `δ = c * ε / L`, the total
`L`-layer error is bounded by `c * ε * exp c * ‖v‖`, completely independent of depth `L`. -/
theorem res_bound {d : Type*} [Fintype d] [DecidableEq d]
    (L : ℕ) (hL : 0 < L) (A B : Fin L → Matrix d d ℝ) (c ε : ℝ)
    (hc : 0 ≤ c) (hε : 0 ≤ ε)
    (hA : ∀ i v, Real.sqrt ((A i *ᵥ v) ⬝ᵥ (A i *ᵥ v)) ≤
      (1 + c / (L : ℝ)) * Real.sqrt (v ⬝ᵥ v))
    (hB : ∀ i v, Real.sqrt ((B i *ᵥ v) ⬝ᵥ (B i *ᵥ v)) ≤
      (1 + c / (L : ℝ)) * Real.sqrt (v ⬝ᵥ v))
    (hDiff : ∀ i v, Real.sqrt (((A i - B i) *ᵥ v) ⬝ᵥ ((A i - B i) *ᵥ v)) ≤
      (c * ε / (L : ℝ)) * Real.sqrt (v ⬝ᵥ v))
    (v : d → ℝ) :
    Real.sqrt (((matProd L A - matProd L B) *ᵥ v) ⬝ᵥ ((matProd L A - matProd L B) *ᵥ v)) ≤
      c * ε * Real.exp c * Real.sqrt (v ⬝ᵥ v) := by
  have hLpos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hM1 : 1 ≤ 1 + c / (L : ℝ) := by
    have : 0 ≤ c / (L : ℝ) := div_nonneg hc hLpos.le
    linarith
  have hδ0 : 0 ≤ c * ε / (L : ℝ) := div_nonneg (mul_nonneg hc hε) hLpos.le
  have hChain := res_chain L A B (1 + c / (L : ℝ)) (c * ε / (L : ℝ)) hM1 hδ0 hA hB hDiff v
  have hExp : (1 + c / (L : ℝ)) ^ L ≤ Real.exp c := by
    have h1 : 1 + c / (L : ℝ) ≤ Real.exp (c / (L : ℝ)) := by
      linarith [Real.add_one_le_exp (c / (L : ℝ))]
    have h2 : (1 + c / (L : ℝ)) ^ L ≤ (Real.exp (c / (L : ℝ))) ^ L :=
      pow_le_pow_left₀ (by linarith) h1 L
    rw [← Real.exp_nat_mul] at h2
    have hMul : (L : ℝ) * (c / (L : ℝ)) = c := mul_div_cancel₀ c hLpos.ne'
    rwa [hMul] at h2
  have hCancel : (L : ℝ) * (c * ε / (L : ℝ)) = c * ε := mul_div_cancel₀ (c * ε) hLpos.ne'
  rw [hCancel] at hChain
  have hFinal : c * ε * (1 + c / (L : ℝ)) ^ L * Real.sqrt (v ⬝ᵥ v) ≤
      c * ε * Real.exp c * Real.sqrt (v ⬝ᵥ v) :=
    mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hExp (mul_nonneg hc hε))
      (Real.sqrt_nonneg _)
  exact le_trans hChain hFinal

/-- Gate 2 counterexample: without `1 / L` residual scaling, a 2-layer chain with `A = 2 I` and
`B = (3 / 2) I` (per-layer error `1 / 2`) compounds error to `7 / 4 > 2 * (1 / 2) = 1`. -/
theorem res_fail :
    let A : Fin 2 → Matrix (Fin 1) (Fin 1) ℝ := fun _ ↦ (2 : ℝ) • 1
    let B : Fin 2 → Matrix (Fin 1) (Fin 1) ℝ := fun _ ↦ ((3 / 2 : ℝ)) • 1
    let v : Fin 1 → ℝ := ![1]
    ((matProd 2 A - matProd 2 B) *ᵥ v) 0 = 7 / 4 := by
  intro A B v
  simp [matProd, A, B, v, Matrix.mulVec, dotProduct]
  norm_num

end DepthStability

/-! ### 5. Natural-Precision Pólya–Gamma Readout & Streaming Cross-Chunk Credit -/

section ReadoutAndChunk

/-- Logistic sigmoid `σ(ψ) = (1 + exp(-ψ))⁻¹`. -/
def sigm (ψ : ℝ) : ℝ :=
  (1 + Real.exp (-ψ))⁻¹

/-- Exact Pólya–Gamma posterior mean precision `ω̄(ψ) = (σ(ψ) - 1/2) / ψ` (limit `1/4` at `0`,
strictly derivative-free). -/
def pgPrec (ψ : ℝ) : ℝ :=
  if ψ = 0 then 1 / 4 else (sigm ψ - 1 / 2) / ψ

/-- Exact Pólya–Gamma secant identity: `pgPrec ψ * ψ = sigm ψ - 1 / 2` for every `ψ`. -/
theorem nat_step (ψ : ℝ) : pgPrec ψ * ψ = sigm ψ - 1 / 2 := by
  by_cases h : ψ = 0
  · subst h
    simp [pgPrec, sigm]
    norm_num
  · simp only [pgPrec, h, ↓reduceIte]
    exact div_mul_cancel₀ _ h

private lemma exp_aux (x : ℝ) (hx : 0 ≤ x) :
    Real.exp x - 1 ≤ (x / 2) * (Real.exp x + 1) := by
  let f : ℝ → ℝ := fun t ↦ (t / 2) * (Real.exp t + 1) - (Real.exp t - 1)
  have hDeriv : ∀ t : ℝ, HasDerivAt f ((1 / 2) * (1 + (t - 1) * Real.exp t)) t := by
    intro t
    have h1 : HasDerivAt (fun s ↦ s / 2) (1 / 2) t := (hasDerivAt_id t).div_const 2
    have h2 : HasDerivAt (fun s ↦ Real.exp s + 1) (Real.exp t) t :=
      (Real.hasDerivAt_exp t).add_const 1
    have h3 : HasDerivAt (fun s ↦ Real.exp s - 1) (Real.exp t) t :=
      (Real.hasDerivAt_exp t).sub_const 1
    have hProd := h1.mul h2
    have hSub := hProd.sub h3
    convert hSub using 1
    ring
  have hNonneg : ∀ t ∈ Set.Ici (0 : ℝ), 0 ≤ deriv f t := by
    intro t _
    rw [(hDeriv t).deriv]
    have hExp : 1 - t ≤ Real.exp (-t) := by linarith [Real.add_one_le_exp (-t)]
    have hPos : 0 < Real.exp t := Real.exp_pos t
    have hMul : (1 - t) * Real.exp t ≤ Real.exp (-t) * Real.exp t :=
      mul_le_mul_of_nonneg_right hExp hPos.le
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at hMul
    linarith
  have hMono : MonotoneOn f (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun t _ ↦ (hDeriv t).continuousAt.continuousWithinAt)
      (fun t _ ↦ (hDeriv t).differentiableAt.differentiableWithinAt)
      (fun t ht ↦ hNonneg t (interior_subset ht))
  have hGe : f 0 ≤ f x := hMono (le_refl (0 : ℝ)) hx hx
  have hF0 : f 0 = 0 := by simp [f]
  have hFx : 0 ≤ f x := by linarith
  dsimp only [f] at hFx
  linarith

/-- Strict positivity, symmetry, and universal `1/4` ceiling of Pólya–Gamma Bayesian precision:
`0 < pgPrec ψ ∧ pgPrec ψ ≤ 1 / 4 ∧ pgPrec (-ψ) = pgPrec ψ` for every `ψ : ℝ`. -/
theorem nat_pos (ψ : ℝ) :
    0 < pgPrec ψ ∧ pgPrec ψ ≤ 1 / 4 ∧ pgPrec (-ψ) = pgPrec ψ := by
  have hSym : ∀ t : ℝ, sigm (-t) - 1 / 2 = -(sigm t - 1 / 2) := by
    intro t
    unfold sigm
    have hPos : 0 < Real.exp t := Real.exp_pos t
    have hNeg : 0 < Real.exp (-t) := Real.exp_pos (-t)
    have hProd : Real.exp t * Real.exp (-t) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hD1 : (1 + Real.exp (- -t)) ≠ 0 := by
      rw [neg_neg]
      linarith
    have hD2 : (1 + Real.exp (-t)) ≠ 0 := by linarith
    field_simp [hD1, hD2]
    nlinarith [hProd]
  have hEven : pgPrec (-ψ) = pgPrec ψ := by
    by_cases h : ψ = 0
    · subst h
      simp [pgPrec]
    · have hNeg : -ψ ≠ 0 := neg_ne_zero.mpr h
      simp only [pgPrec, h, hNeg, ↓reduceIte, hSym ψ, neg_div_neg_eq]
  have hPosCase : ∀ t : ℝ, 0 < t → 0 < pgPrec t ∧ pgPrec t ≤ 1 / 4 := by
    intro t ht
    have hne : t ≠ 0 := ht.ne'
    simp only [pgPrec, hne, ↓reduceIte]
    have hExpPos : 0 < Real.exp t := Real.exp_pos t
    have hExpGt : 1 < Real.exp t := Real.one_lt_exp_iff.mpr ht
    have hExpNeg : 0 < Real.exp (-t) := Real.exp_pos (-t)
    have hProd : Real.exp t * Real.exp (-t) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hDen : 0 < 1 + Real.exp (-t) := by linarith
    have hNum : sigm t - 1 / 2 = (Real.exp t - 1) / (2 * (Real.exp t + 1)) := by
      unfold sigm
      have hD1 : 1 + Real.exp (-t) ≠ 0 := hDen.ne'
      have hD2 : Real.exp t + 1 ≠ 0 := by linarith
      field_simp [hD1, hD2]
      nlinarith [hProd]
    rw [hNum, div_div]
    constructor
    · exact div_pos (by linarith) (by nlinarith)
    · rw [div_le_div_iff₀ (by nlinarith) (by norm_num)]
      have hU := exp_aux t ht.le
      linarith
  by_cases h0 : ψ = 0
  · subst h0
    simp only [pgPrec, neg_zero, ↓reduceIte]
    norm_num
  · rcases lt_or_gt_of_ne h0 with hlt | hgt
    · have hPos := hPosCase (-ψ) (neg_pos.mpr hlt)
      rw [hEven] at hPos
      exact ⟨hPos.1, hPos.2, hEven⟩
    · have hPos := hPosCase ψ hgt
      exact ⟨hPos.1, hPos.2, hEven⟩

/-- Exact visit-count invariance of natural-precision Bayesian readout:
a token visited `N` times with accumulated residual `N * r` and accumulated precision `N * τ`
receives the exact calibrated step `(N * r) / (N * τ) = r / τ` independent of `N > 0`. -/
theorem nat_bal (N : ℕ) (hN : 0 < N) (r τ : ℝ) (hτ : τ ≠ 0) :
    ((N : ℝ) * r) / ((N : ℝ) * τ) = r / τ := by
  have hN0 : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  field_simp [hN0, hτ]

/-- Exact causal intra-chunk + cross-chunk value credit decomposition across `M` chunks of size `C`:
every causal credit sum over `(c_s, i_s) ≤ t` equals intra-chunk credit plus cross-chunk credit
with zero dropped cross-chunk terms. -/
theorem chunk_exact {M C d : ℕ}
    (a : (Fin M × Fin C) → (Fin M × Fin C) → ℝ)
    (r : (Fin M × Fin C) → (Fin d → ℝ)) (c_s : Fin M) (i_s : Fin C) :
    (∑ t : Fin M × Fin C,
        if (c_s < t.1 ∨ (c_s = t.1 ∧ i_s ≤ t.2)) then a t (c_s, i_s) • r t else 0) =
      (∑ j : Fin C, if i_s ≤ j then a (c_s, j) (c_s, i_s) • r (c_s, j) else 0) +
      (∑ c_t : Fin M, if c_s < c_t then
        ∑ j : Fin C, a (c_t, j) (c_s, i_s) • r (c_t, j) else 0) := by
  rw [Fintype.sum_prod_type]
  have hSplit : ∀ c_t : Fin M,
      (∑ j : Fin C,
          if (c_s < c_t ∨ (c_s = c_t ∧ i_s ≤ j)) then
            a (c_t, j) (c_s, i_s) • r (c_t, j) else 0) =
        (if c_t = c_s then
          ∑ j : Fin C, if i_s ≤ j then a (c_s, j) (c_s, i_s) • r (c_s, j) else 0 else 0) +
        (if c_s < c_t then
          ∑ j : Fin C, a (c_t, j) (c_s, i_s) • r (c_t, j) else 0) := by
    intro c_t
    by_cases hEq : c_t = c_s
    · subst hEq
      simp
    · by_cases hLt : c_s < c_t
      · have hNe : c_s ≠ c_t := fun h ↦ hEq h.symm
        simp [hEq, hLt]
      · have hNe : c_s ≠ c_t := fun h ↦ hEq h.symm
        simp [hEq, hLt, hNe]
  simp_rw [hSplit, Finset.sum_add_distrib]
  simp

/-- Exact `O(|U|)` streaming reverse-chunk factorization for compact cross-chunk attention:
when cross-chunk attention factors through summary bank `U` (`a (c_t, j) s = ∑ u, α (c_t, j) u *
β u s`), the entire cross-chunk value credit equals `∑ u, β u s • R_sum u`. -/
theorem chunk_fact {M C d : ℕ} {U : Type*} [Fintype U]
    (a : (Fin M × Fin C) → (Fin M × Fin C) → ℝ)
    (α : (Fin M × Fin C) → U → ℝ) (β : U → (Fin M × Fin C) → ℝ)
    (r : (Fin M × Fin C) → (Fin d → ℝ)) (c_s : Fin M) (i_s : Fin C)
    (hFact : ∀ c_t : Fin M, c_s < c_t → ∀ j : Fin C,
      a (c_t, j) (c_s, i_s) = ∑ u : U, α (c_t, j) u * β u (c_s, i_s)) :
    (∑ c_t : Fin M, if c_s < c_t then
        ∑ j : Fin C, a (c_t, j) (c_s, i_s) • r (c_t, j) else 0) =
      ∑ u : U, β u (c_s, i_s) •
        (∑ c_t : Fin M, if c_s < c_t then
          ∑ j : Fin C, α (c_t, j) u • r (c_t, j) else 0) := by
  have hChunk : ∀ c_t : Fin M,
      (if c_s < c_t then ∑ j : Fin C, a (c_t, j) (c_s, i_s) • r (c_t, j) else 0) =
        ∑ u : U, β u (c_s, i_s) •
          (if c_s < c_t then ∑ j : Fin C, α (c_t, j) u • r (c_t, j) else 0) := by
    intro c_t
    by_cases hLt : c_s < c_t
    · simp only [hLt, ↓reduceIte]
      have hInner : ∀ j : Fin C,
          a (c_t, j) (c_s, i_s) • r (c_t, j) =
            ∑ u : U, β u (c_s, i_s) • (α (c_t, j) u • r (c_t, j)) := by
        intro j
        rw [hFact c_t hLt j, Finset.sum_smul]
        refine Finset.sum_congr rfl fun u _ ↦ ?_
        rw [mul_comm, mul_smul]
      simp_rw [hInner]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun u _ ↦ ?_
      rw [Finset.smul_sum]
    · simp [hLt]
  simp_rw [hChunk]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun u _ ↦ ?_
  rw [Finset.smul_sum]

/-- Gate 2 counterexample: on 2 chunks where chunk 1 attends exclusively to chunk 0,
intra-chunk truncation produces `0` credit while exact causal credit is `1`. -/
theorem chunk_drop :
    let a : (Fin 2 × Fin 1) → (Fin 2 × Fin 1) → ℝ :=
      fun t s ↦ if t.1 = 1 ∧ s.1 = 0 then 1 else 0
    let r : (Fin 2 × Fin 1) → (Fin 1 → ℝ) := fun _ ↦ ![1]
    (∑ j : Fin 1, if (0 : Fin 1) ≤ j then a (0, j) (0, 0) • r (0, j) else 0) 0 = 0 ∧
    (∑ t : Fin 2 × Fin 1,
      if ((0 : Fin 2) < t.1 ∨ ((0 : Fin 2) = t.1 ∧ (0 : Fin 1) ≤ t.2)) then
        a t (0, 0) • r t else 0) 0 = 1 := by
  intro a r
  constructor
  · simp [a, r]
  · rw [Fintype.sum_prod_type]
    simp [a, r, Fin.sum_univ_two]

end ReadoutAndChunk

/-! ### 6. Local-Scale ENN Operator Transport (`enn_woodbury`, `enn_align`, `enn_stein`, `enn_center`) -/

section EnnTransport

/-- Exact Woodbury push-through identity for dual local-linear ENN transport:
if `SinvD * (Xᵀ X + τ I_d) = I_d` and `(X Xᵀ + τ I_k) * SinvK = I_k`, then
`SinvD * Xᵀ = Xᵀ * SinvK`, reducing per-token `d × d` ridge solves to `k × k`. -/
theorem enn_woodbury {k d : Type*} [Fintype k] [Fintype d] [DecidableEq k] [DecidableEq d]
    (X : Matrix k d ℝ) (SinvD : Matrix d d ℝ) (SinvK : Matrix k k ℝ) (tau : ℝ)
    (hD : SinvD * (Xᵀ * X + tau • (1 : Matrix d d ℝ)) = 1)
    (hK : (X * Xᵀ + tau • (1 : Matrix k k ℝ)) * SinvK = 1) :
    SinvD * Xᵀ = Xᵀ * SinvK := by
  have hPush : (Xᵀ * X + tau • (1 : Matrix d d ℝ)) * Xᵀ =
      Xᵀ * (X * Xᵀ + tau • (1 : Matrix k k ℝ)) := by
    simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]
  calc
    SinvD * Xᵀ = SinvD * (Xᵀ * ((X * Xᵀ + tau • (1 : Matrix k k ℝ)) * SinvK)) := by
          rw [hK, Matrix.mul_one]
    _ = SinvD * ((Xᵀ * (X * Xᵀ + tau • (1 : Matrix k k ℝ))) * SinvK) := by
          simp only [Matrix.mul_assoc]
    _ = SinvD * (((Xᵀ * X + tau • (1 : Matrix d d ℝ)) * Xᵀ) * SinvK) := by
          rw [← hPush]
    _ = (SinvD * (Xᵀ * X + tau • (1 : Matrix d d ℝ))) * (Xᵀ * SinvK) := by
          simp only [Matrix.mul_assoc]
    _ = Xᵀ * SinvK := by rw [hD, Matrix.one_mul]

/-- Exact unconditional nonnegative alignment of Dual Woodbury ENN local-linear pullback
with the true local chain-rule pullback `Jᵀ δ` on any locally affine neighborhood
`ΔX = ΔH * Jᵀ` (arbitrary rectangular `J`, arbitrary `K`, and any `τ ≥ 0`):
`(Jᵀ δ) ⬝ᵥ (ΔHᵀ (SinvK (ΔX δ))) = ‖ΔXᵀ α‖² + τ ‖α‖² ≥ 0`, where `α = SinvK (ΔX δ)`. -/
theorem enn_align {k d m : Type*} [Fintype k] [Fintype d] [Fintype m] [DecidableEq k]
    (dH : Matrix k m ℝ) (J : Matrix d m ℝ) (SinvK : Matrix k k ℝ) (tau : ℝ) (delta : d → ℝ)
    (hTau : 0 ≤ tau)
    (hInv : ( (dH * Jᵀ) * (dH * Jᵀ)ᵀ + tau • (1 : Matrix k k ℝ)) * SinvK = 1) :
    let dX : Matrix k d ℝ := dH * Jᵀ
    let alpha : k → ℝ := SinvK *ᵥ (dX *ᵥ delta)
    (Jᵀ *ᵥ delta) ⬝ᵥ (dHᵀ *ᵥ alpha) =
      (dXᵀ *ᵥ alpha) ⬝ᵥ (dXᵀ *ᵥ alpha) + tau * (alpha ⬝ᵥ alpha) ∧
    0 ≤ (Jᵀ *ᵥ delta) ⬝ᵥ (dHᵀ *ᵥ alpha) := by
  intro dX alpha
  have hRecon : (dX * dXᵀ + tau • (1 : Matrix k k ℝ)) *ᵥ alpha = dX *ᵥ delta := by
    dsimp only [alpha]
    rw [Matrix.mulVec_mulVec, hInv, Matrix.one_mulVec]
  have hLhs : (Jᵀ *ᵥ delta) ⬝ᵥ (dHᵀ *ᵥ alpha) = (dX *ᵥ delta) ⬝ᵥ alpha := by
    calc
      (Jᵀ *ᵥ delta) ⬝ᵥ (dHᵀ *ᵥ alpha)
          = (dH *ᵥ (Jᵀ *ᵥ delta)) ⬝ᵥ alpha := by
              rw [Matrix.dotProduct_mulVec]
              simp only [Matrix.vecMul_transpose]
      _ = (dX *ᵥ delta) ⬝ᵥ alpha := by
              simp only [dX, Matrix.mulVec_mulVec]
  have hQuad : ((dX * dXᵀ) *ᵥ alpha) ⬝ᵥ alpha = (dXᵀ *ᵥ alpha) ⬝ᵥ (dXᵀ *ᵥ alpha) := by
    rw [← Matrix.mulVec_mulVec]
    calc
      (dX *ᵥ (dXᵀ *ᵥ alpha)) ⬝ᵥ alpha
          = alpha ⬝ᵥ (dX *ᵥ (dXᵀ *ᵥ alpha)) := dotProduct_comm _ _
      _ = (alpha ᵥ* dX) ⬝ᵥ (dXᵀ *ᵥ alpha) := Matrix.dotProduct_mulVec alpha dX (dXᵀ *ᵥ alpha)
      _ = (dXᵀ *ᵥ alpha) ⬝ᵥ (dXᵀ *ᵥ alpha) := by rw [Matrix.mulVec_transpose]
  have hEq : (Jᵀ *ᵥ delta) ⬝ᵥ (dHᵀ *ᵥ alpha) =
      (dXᵀ *ᵥ alpha) ⬝ᵥ (dXᵀ *ᵥ alpha) + tau * (alpha ⬝ᵥ alpha) := by
    rw [hLhs, ← hRecon]
    simp only [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec,
      add_dotProduct, smul_dotProduct, smul_eq_mul, hQuad]
  refine ⟨hEq, ?_⟩
  rw [hEq]
  have h1 : 0 ≤ (dXᵀ *ᵥ alpha) ⬝ᵥ (dXᵀ *ᵥ alpha) := by
    simp only [dotProduct]
    exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg _
  have h2 : 0 ≤ alpha ⬝ᵥ alpha := by
    simp only [dotProduct]
    exact Finset.sum_nonneg fun i _ ↦ mul_self_nonneg _
  nlinarith

/-- Exact hierarchical Stein residual decomposition:
`B₀ᵀ δ + (ΔH - ΔX B₀)ᵀ α = B₀ᵀ (δ - ΔXᵀ α) + ΔHᵀ α`, eliminating materialization of
global residuals `H - X B₀` by shifting the off-tangent residual `δ^⊥ = δ - ΔXᵀ α`. -/
theorem enn_stein {k d m : Type*} [Fintype k] [Fintype d] [Fintype m]
    (B0 : Matrix d m ℝ) (dX : Matrix k d ℝ) (dH : Matrix k m ℝ)
    (delta : d → ℝ) (alpha : k → ℝ) :
    B0ᵀ *ᵥ delta + (dH - dX * B0)ᵀ *ᵥ alpha =
      B0ᵀ *ᵥ (delta - dXᵀ *ᵥ alpha) + dHᵀ *ᵥ alpha := by
  rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.sub_mulVec, Matrix.mulVec_sub,
    Matrix.mulVec_mulVec]
  abel

/-- Exact zero-centering identity for weighted ENN-Chart cross-covariances:
for any normalized weights `∑_s w_s = 1` with weighted mean `xBar i = ∑_s w_s x_{s,i}` and
arbitrary constant vector `hBar`, `∑_s w_s (x_{s,i} - xBar i) (h_{s,j} - hBar j) =
∑_s w_s (x_{s,i} - xBar i) h_{s,j}` — eliminating any centering pass over hidden site `H`. -/
theorem enn_center {ι : Type*} [Fintype ι]
    (w : ι → ℝ) (hw : ∑ s : ι, w s = 1) (x h : ι → ℝ) (hBar : ℝ) :
    let xBar : ℝ := ∑ s : ι, w s * x s
    ∑ s : ι, w s * (x s - xBar) * (h s - hBar) =
      ∑ s : ι, w s * (x s - xBar) * h s := by
  intro xBar
  have hZero : ∑ s : ι, w s * (x s - xBar) = 0 := by
    have hDist : ∀ s : ι, w s * (x s - xBar) = w s * x s - w s * xBar := fun s ↦ by ring
    simp_rw [hDist, Finset.sum_sub_distrib, ← Finset.sum_mul, hw, one_mul]
    simp [xBar]
  have hExpand : ∀ s : ι,
      w s * (x s - xBar) * (h s - hBar) =
        w s * (x s - xBar) * h s - w s * (x s - xBar) * hBar := fun s ↦ by ring
  simp_rw [hExpand, Finset.sum_sub_distrib, ← Finset.sum_mul, hZero, zero_mul, sub_zero]

end EnnTransport

end

end

end BauxResearch.Optimization.BayesOp
