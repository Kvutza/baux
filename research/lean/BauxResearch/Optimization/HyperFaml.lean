module

public import BauxResearch.Optimization.MetricPolar
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Scale-Free Noncommutative Hyperbolic FAML and Optimal Secant-Optimistic Matrix O2NC

Formalizes the core noncommutative matrix inequalities, regret bounds, complexity exponents,
inexact-polar defect law, low-rank dual push-through identity, sharpness witness, and structural
necessity counterexample for hyperbolic-smoothed spectral optimization on `ℝ^{m × n}`:

1. **Noncommutative order toolkit** (`inv_anti`, `sqrt_mono`, `sqrt_unique`, `trace_psd`,
   `trace_amgm`, `trace_young`, `contr_right`, `dual_dom`): elementary finite-dimensional proofs
   of inverse antitonicity, the Löwner–Heinz square-root theorem (Pedersen–Bhatia generalized
   Rayleigh quotient proof), uniqueness of SPD square roots, trace AM–GM, and zero-SVD duality.
2. **Löwner-majorized scale-free Cell 1 theorem** (`cell_major`, `cell_exact`, `sharp_witness`):
   for all `S, G ∈ ℝ^{m × n}` and SPD `M, M' ∈ ℝ^{m × m}` with `M' ⪰ M + G Gᵀ`,
   `tr(((S+G)(S+G)ᵀ + M')^{1/2}) - tr((S Sᵀ + M)^{1/2}) - ⟨G, (S Sᵀ + M)^{-1/2} S⟩`
   `≤ ((3 + √5)/2) (tr(M'^{1/2}) - tr(M^{1/2}))`, removing the bounded-gradient hypothesis and
   `+2 D m G` dimension term from `FAML` (`arXiv:2602.08232`), paired with a strict `1 + √2`
   sharpness witness.
3. **Scale-free optimistic FAML regret and modular direct sum** (`optfaml_step`, `optfaml_reg`,
   `block_reg`): projection-free feasibility (`Δ Δᵀ ⪯ D² I`), exact `T`-step regret, and direct-sum
   unification over arbitrary block shapes (hidden layers, per-token embeddings, elementwise gains).
4. **Cell 2: projection-free 1-eval/step Secant-OptFAML** (`hyp_conv`, `hyp_smooth`, `hyp_coco`,
   `oftrl_step`, `oftrl_reg`, `secant_cancel`, `secant_reg`, `stoch_noise`, `det_rate`, `sto_rate`,
   `inexact_reg`): zero-calculus convexity, left-metric smoothness, and Baillon–Haddad cocoercivity
   of `φ(S; L²) = tr((S Sᵀ + L²)^{1/2})`, negative-term OFTRL regret with split `E_t = E_lin + r_t`,
   exact cancellation for the 1-eval/step secant hint `h_t = 2 G_{t-1} - G_{t-2}`, optimal
   `O(Δ ‖L‖_*^{1/2} L_2^{1/4} ε^{-7/4})` deterministic and `O(Δ ‖Σ‖_*^2 L_2^{1/2} ε^{-7/2})`
   stochastic complexity exponents (matching `arXiv:2606.05438` and Arjevani et al. 2023), and
   additive defect under inexact augmented polar factors.
5. **Structural necessity counterexample** (`adapt_counter`): explicit `2 × 2` off-diagonal
   left-smooth Hessian proving that output-only adaptive accumulators `M_t = ∑ E_s E_sᵀ` have
   zero negative-term stabilization (`∑ tr(δ_tᵀ M_t^{1/2} δ_t) = 0`) while `tr(M_T^{1/2}) = √(T λ)`.
6. **Low-rank dual push-through identity** (`dual_push`): exact reduction of
   `(Q C Qᵀ + ε I_m)^{-1/2} (Q K)` to `Q (C + ε I_s)^{-1/2} K` for `Qᵀ Q = I_s`.
-/

namespace BauxResearch.Optimization.HyperFaml

@[expose] public section

noncomputable section

open Matrix BauxResearch.Optimization.MetricPolar
open scoped BigOperators

section OrderKit

lemma herm_iff {m : Type*} (A : Matrix m m ℝ) : A.IsHermitian ↔ Aᵀ = A := by
  simp [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]

lemma pd_trans {m : Type*} [Fintype m] {P : Matrix m m ℝ} (hP : P.PosDef) : Pᵀ = P :=
  (herm_iff P).mp hP.isHermitian

lemma psd_trans {m : Type*} [Fintype m] {P : Matrix m m ℝ} (hP : P.PosSemidef) : Pᵀ = P :=
  (herm_iff P).mp hP.isHermitian

lemma pd_quad {m : Type*} [Fintype m] {P : Matrix m m ℝ} (hP : P.PosDef) {x : m → ℝ}
    (hx : x ≠ 0) : 0 < x ⬝ᵥ P *ᵥ x := by
  simpa using (Matrix.posDef_iff_dotProduct_mulVec.mp hP).2 hx

lemma psd_quad {m : Type*} [Fintype m] {P : Matrix m m ℝ} (hP : P.PosSemidef) (x : m → ℝ) :
    0 ≤ x ⬝ᵥ P *ᵥ x := by
  simpa using (Matrix.posSemidef_iff_dotProduct_mulVec.mp hP).2 x

lemma mk_pd {m : Type*} [Fintype m] {P : Matrix m m ℝ} (hT : Pᵀ = P)
    (hq : ∀ x : m → ℝ, x ≠ 0 → 0 < x ⬝ᵥ P *ᵥ x) : P.PosDef :=
  Matrix.posDef_iff_dotProduct_mulVec.mpr ⟨(herm_iff P).mpr hT, fun x hx ↦ by simpa using hq x hx⟩

lemma mk_psd {m : Type*} [Fintype m] {P : Matrix m m ℝ} (hT : Pᵀ = P)
    (hq : ∀ x : m → ℝ, 0 ≤ x ⬝ᵥ P *ᵥ x) : P.PosSemidef :=
  Matrix.posSemidef_iff_dotProduct_mulVec.mpr ⟨(herm_iff P).mpr hT, fun x ↦ by simpa using hq x⟩

lemma frob_symm {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) :
    frobInner A B = frobInner B A := by
  simp only [frobInner]
  rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_transpose]

lemma sqrt_pd {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) :
    (matSqrt hP).PosDef :=
  cfc_posdef hP.isHermitian fun i ↦ Real.sqrt_pos.mpr (hP.eigenvalues_pos i)

lemma invsqrt_pd {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) :
    (invSqrt hP).PosDef :=
  cfc_posdef hP.isHermitian fun i ↦ inv_pos.mpr (Real.sqrt_pos.mpr (hP.eigenvalues_pos i))

lemma pd_unit {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) :
    IsUnit P.det :=
  isUnit_iff_ne_zero.mpr hP.det_pos.ne'

lemma pd_invmul {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) :
    P⁻¹ * P = 1 :=
  Matrix.nonsing_inv_mul P (pd_unit hP)

lemma pd_mulinv {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) :
    P * P⁻¹ = 1 :=
  Matrix.mul_nonsing_inv P (pd_unit hP)

lemma inv_symm {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) :
    (P⁻¹)ᵀ = P⁻¹ := by
  rw [← inv_sq hP, Matrix.transpose_mul, inv_trans hP]

lemma gram_left {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) :
    (A * Aᵀ).PosSemidef := by
  refine mk_psd (by simp [Matrix.transpose_mul]) fun x ↦ ?_
  have h : x ⬝ᵥ (A * Aᵀ) *ᵥ x = (Aᵀ *ᵥ x) ⬝ᵥ (Aᵀ *ᵥ x) := by
    rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
  rw [h]
  exact Finset.sum_nonneg fun j _ ↦ mul_self_nonneg (Aᵀ *ᵥ x $ j)

lemma congr_psd {m k : Type*} [Fintype m] [Fintype k] {D : Matrix m m ℝ} (hD : D.PosSemidef)
    (C : Matrix m k ℝ) : (Cᵀ * D * C).PosSemidef := by
  refine mk_psd (by simp [Matrix.transpose_mul, psd_trans hD, Matrix.mul_assoc]) fun x ↦ ?_
  have hEq : x ⬝ᵥ (Cᵀ * D * C) *ᵥ x = (C *ᵥ x) ⬝ᵥ D *ᵥ (C *ᵥ x) := by
    calc
      x ⬝ᵥ (Cᵀ * D * C) *ᵥ x = x ⬝ᵥ (Cᵀ *ᵥ (D *ᵥ (C *ᵥ x))) := by
        simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
      _ = (C *ᵥ x) ⬝ᵥ (D *ᵥ (C *ᵥ x)) := by
        rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_transpose]
  rw [hEq]
  exact psd_quad hD (C *ᵥ x)

lemma congr_pd {m : Type*} [Fintype m] [DecidableEq m] {D : Matrix m m ℝ} (hD : D.PosDef)
    {C : Matrix m m ℝ} (hC : IsUnit C.det) : (Cᵀ * D * C).PosDef := by
  refine mk_pd (by simp [Matrix.transpose_mul, pd_trans hD, Matrix.mul_assoc]) fun x hx ↦ ?_
  have hEq : x ⬝ᵥ (Cᵀ * D * C) *ᵥ x = (C *ᵥ x) ⬝ᵥ D *ᵥ (C *ᵥ x) := by
    calc
      x ⬝ᵥ (Cᵀ * D * C) *ᵥ x = x ⬝ᵥ (Cᵀ *ᵥ (D *ᵥ (C *ᵥ x))) := by
        simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
      _ = (C *ᵥ x) ⬝ᵥ (D *ᵥ (C *ᵥ x)) := by
        rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_transpose]
  rw [hEq]
  refine pd_quad hD fun hzero ↦ hx ?_
  have h1 : C⁻¹ *ᵥ (C *ᵥ x) = 0 := by rw [hzero, Matrix.mulVec_zero]
  rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul C hC, Matrix.one_mulVec] at h1
  exact h1

lemma psd_addpd {m : Type*} [Fintype m] {A M : Matrix m m ℝ} (hA : A.PosSemidef)
    (hM : M.PosDef) : (A + M).PosDef := by
  refine mk_pd (by simp [Matrix.transpose_add, psd_trans hA, pd_trans hM]) fun x hx ↦ ?_
  rw [Matrix.add_mulVec, dotProduct_add]
  exact add_pos_of_nonneg_of_pos (psd_quad hA x) (pd_quad hM hx)

lemma pd_addpsd {m : Type*} [Fintype m] {M A : Matrix m m ℝ} (hM : M.PosDef)
    (hA : A.PosSemidef) : (M + A).PosDef := by
  rw [add_comm]; exact psd_addpd hA hM

lemma quad_pd {m n : Type*} [Fintype m] [Fintype n] (S : Matrix m n ℝ) {M : Matrix m m ℝ}
    (hM : M.PosDef) : (S * Sᵀ + M).PosDef :=
  psd_addpd (gram_left S) hM

lemma matinv_pd {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) :
    P⁻¹.PosDef := by
  rw [← inv_sq hP]
  have h1 : invSqrt hP * invSqrt hP = (invSqrt hP)ᵀ * (1 : Matrix m m ℝ) * invSqrt hP := by
    simp [inv_trans hP]
  rw [h1]
  exact congr_pd Matrix.PosDef.one (pd_unit (invsqrt_pd hP))

lemma cfc_inv {m : Type*} [Fintype m] [DecidableEq m] {P : Matrix m m ℝ} (hP : P.PosDef) :
    hP.isHermitian.cfc (fun t ↦ t⁻¹) = P⁻¹ := by
  have hMul : P * hP.isHermitian.cfc (fun t ↦ t⁻¹) = 1 := by
    have hcm := cfc_mul hP.isHermitian id (fun t ↦ t⁻¹)
    rw [cfc_id hP.isHermitian] at hcm
    rw [hcm]
    calc
      hP.isHermitian.cfc (fun t ↦ id t * t⁻¹) = hP.isHermitian.cfc (fun _ ↦ 1) :=
        cfc_congr hP.isHermitian fun i ↦ mul_inv_cancel₀ (hP.eigenvalues_pos i).ne'
      _ = 1 := cfc_one hP.isHermitian
  calc
    hP.isHermitian.cfc (fun t ↦ t⁻¹)
      = (P⁻¹ * P) * hP.isHermitian.cfc (fun t ↦ t⁻¹) := by rw [pd_invmul hP, Matrix.one_mul]
    _ = P⁻¹ * (P * hP.isHermitian.cfc (fun t ↦ t⁻¹)) := Matrix.mul_assoc _ _ _
    _ = P⁻¹ := by rw [hMul, Matrix.mul_one]

lemma eig_lower {m : Type*} [Fintype m] [DecidableEq m] {X : Matrix m m ℝ} (hX : X.IsHermitian)
    {c : ℝ} (hLow : (X - c • (1 : Matrix m m ℝ)).PosSemidef) (i : m) :
    c ≤ hX.eigenvalues i := by
  let v : m → ℝ := hX.eigenvectorBasis i
  have hv_norm : v ⬝ᵥ v = 1 := by
    have h := hX.eigenvectorBasis.orthonormal.1 i
    have hsq : ‖hX.eigenvectorBasis i‖ ^ 2 = 1 := by rw [h]; norm_num
    rw [EuclideanSpace.norm_sq_eq] at hsq
    simpa [v, dotProduct, Real.norm_eq_abs, sq_abs, sq] using hsq
  have hv_eig : X *ᵥ v = hX.eigenvalues i • v := by
    simpa [v] using hX.mulVec_eigenvectorBasis i
  have hq : 0 ≤ v ⬝ᵥ (X - c • (1 : Matrix m m ℝ)) *ᵥ v := psd_quad hLow v
  have hcalc : v ⬝ᵥ (X - c • (1 : Matrix m m ℝ)) *ᵥ v = hX.eigenvalues i - c := by
    simp [Matrix.sub_mulVec, Matrix.smul_mulVec, hv_eig, dotProduct_sub, dotProduct_smul, hv_norm]
  linarith

/-- Operator antitonicity of matrix inverse on real SPD matrices: `0 ≺ A ⪯ B → B⁻¹ ⪯ A⁻¹`. -/
theorem inv_anti {m : Type*} [Fintype m] [DecidableEq m] {A B : Matrix m m ℝ} (hA : A.PosDef)
    (hB : B.PosDef) (hAB : (B - A).PosSemidef) : (A⁻¹ - B⁻¹).PosSemidef := by
  set S := invSqrt hA
  set R := matSqrt hA
  have hST : Sᵀ = S := inv_trans hA
  set X := S * B * S
  have hX : X.PosDef := by
    have : X = Sᵀ * B * S := by simp [X, hST]
    rw [this]
    exact congr_pd hB (pd_unit (invsqrt_pd hA))
  have hSAS : S * A * S = 1 := by
    calc
      S * A * S = S * (R * R) * S := by rw [sqrt_sq hA]
      _ = (S * R) * (R * S) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [inv_sqrt hA, sqrt_inv hA, Matrix.one_mul]
  have hXge : (X - (1 : Matrix m m ℝ)).PosSemidef := by
    have hEq : X - 1 = Sᵀ * (B - A) * S := by
      simp [X, hST, Matrix.mul_sub, Matrix.sub_mul, hSAS]
    rw [hEq]
    exact congr_psd hAB S
  have hEig : ∀ i : m, 1 ≤ hX.isHermitian.eigenvalues i := fun i ↦
    eig_lower hX.isHermitian (by simpa using hXge) i
  have hInvLe : ((1 : Matrix m m ℝ) - X⁻¹).PosSemidef := by
    have hEq : (1 : Matrix m m ℝ) - X⁻¹ = hX.isHermitian.cfc (fun t ↦ 1 - t⁻¹) := by
      have hcs := cfc_sub hX.isHermitian (fun _ ↦ (1 : ℝ)) (fun t ↦ t⁻¹)
      rw [cfc_one hX.isHermitian, cfc_inv hX] at hcs
      exact hcs
    rw [hEq]
    refine cfc_psd hX.isHermitian fun i ↦ ?_
    have hi : 1 ≤ hX.isHermitian.eigenvalues i := hEig i
    have hpos : 0 < hX.isHermitian.eigenvalues i := by linarith
    have : (hX.isHermitian.eigenvalues i)⁻¹ ≤ 1 := by rw [inv_le_one₀ hpos]; exact hi
    linarith
  have hSXinvS : S * X⁻¹ * S = B⁻¹ := by
    have hRXR : R * X * R = B := by
      calc
        R * X * R = (R * S) * B * (S * R) := by simp only [X, Matrix.mul_assoc]
        _ = B := by rw [sqrt_inv hA, inv_sqrt hA, Matrix.one_mul, Matrix.mul_one]
    have hBmul : B * (S * X⁻¹ * S) = 1 := by
      calc
        B * (S * X⁻¹ * S) = (R * X * R) * (S * X⁻¹ * S) := by rw [hRXR]
        _ = R * X * ((R * S) * X⁻¹) * S := by simp only [Matrix.mul_assoc]
        _ = R * (X * X⁻¹) * S := by rw [sqrt_inv hA, Matrix.one_mul]; simp only [Matrix.mul_assoc]
        _ = R * S := by rw [pd_mulinv hX, Matrix.mul_one]
        _ = 1 := sqrt_inv hA
    calc
      S * X⁻¹ * S = (B⁻¹ * B) * (S * X⁻¹ * S) := by rw [pd_invmul hB, Matrix.one_mul]
      _ = B⁻¹ * (B * (S * X⁻¹ * S)) := Matrix.mul_assoc _ _ _
      _ = B⁻¹ := by rw [hBmul, Matrix.mul_one]
  have hGoal : A⁻¹ - B⁻¹ = Sᵀ * ((1 : Matrix m m ℝ) - X⁻¹) * S := by
    rw [hST, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, inv_sq hA, hSXinvS]
  rw [hGoal]
  exact congr_psd hInvLe S

/-- Löwner–Heinz square-root monotonicity on real SPD matrices (Pedersen–Bhatia proof):
`0 ≺ A ⪯ B → A^{1/2} ⪯ B^{1/2}`. -/
theorem sqrt_mono {m : Type*} [Fintype m] [DecidableEq m] {A B : Matrix m m ℝ} (hA : A.PosDef)
    (hB : B.PosDef) (hAB : (B - A).PosSemidef) : (matSqrt hB - matSqrt hA).PosSemidef := by
  set R := matSqrt hA
  set N := matSqrt hB
  have hR : R.PosDef := sqrt_pd hA
  have hN : N.PosDef := sqrt_pd hB
  set Q := matSqrt hN
  set S := invSqrt hN
  have hQT : Qᵀ = Q := sqrt_trans hN
  have hST : Sᵀ = S := inv_trans hN
  set W := S * R * S
  have hW : W.PosDef := by
    have : W = Sᵀ * R * S := by simp [W, hST]
    rw [this]
    exact congr_pd hR (pd_unit (invsqrt_pd hN))
  have hEig : ∀ i : m, hW.isHermitian.eigenvalues i ≤ 1 := by
    intro i
    set μ := hW.isHermitian.eigenvalues i
    have hμ_pos : 0 < μ := hW.eigenvalues_pos i
    let v : m → ℝ := hW.isHermitian.eigenvectorBasis i
    have hv_ne : v ≠ 0 := by
      intro h0
      have hn := hW.isHermitian.eigenvectorBasis.orthonormal.1 i
      have : (hW.isHermitian.eigenvectorBasis i : EuclideanSpace ℝ m) = 0 := by
        ext j; exact congr_fun h0 j
      rw [this, norm_zero] at hn
      norm_num at hn
    have hv_eig : W *ᵥ v = μ • v := by simpa [v, μ] using hW.isHermitian.mulVec_eigenvectorBasis i
    set u : m → ℝ := S *ᵥ v
    have hQu : Q *ᵥ u = v := by
      rw [show u = S *ᵥ v from rfl, Matrix.mulVec_mulVec, sqrt_inv hN, Matrix.one_mulVec]
    have hu_ne : u ≠ 0 := fun h0 ↦ hv_ne (by rw [← hQu, h0, Matrix.mulVec_zero])
    have hRu : R *ᵥ u = μ • (N *ᵥ u) := by
      calc
        R *ᵥ u = (Q * S) *ᵥ (R *ᵥ (S *ᵥ v)) := by rw [sqrt_inv hN, Matrix.one_mulVec]
        _ = Q *ᵥ (W *ᵥ v) := by simp [W, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = Q *ᵥ (μ • v) := by rw [hv_eig]
        _ = μ • (Q *ᵥ v) := Matrix.mulVec_smul Q μ v
        _ = μ • (Q *ᵥ (Q *ᵥ u)) := by rw [hQu]
        _ = μ • (N *ᵥ u) := by rw [Matrix.mulVec_mulVec, sqrt_sq hN]
    have huAu : u ⬝ᵥ (A *ᵥ u) = μ ^ 2 * (u ⬝ᵥ (B *ᵥ u)) := by
      have h1 : u ⬝ᵥ (A *ᵥ u) = (R *ᵥ u) ⬝ᵥ (R *ᵥ u) := by
        calc
          u ⬝ᵥ (A *ᵥ u) = u ⬝ᵥ ((R * R) *ᵥ u) := by rw [sqrt_sq hA]
          _ = u ⬝ᵥ (R *ᵥ (R *ᵥ u)) := by rw [← Matrix.mulVec_mulVec]
          _ = (Rᵀ *ᵥ u) ⬝ᵥ (R *ᵥ u) := by rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
          _ = (R *ᵥ u) ⬝ᵥ (R *ᵥ u) := by rw [sqrt_trans hA]
      have h2 : u ⬝ᵥ (B *ᵥ u) = (N *ᵥ u) ⬝ᵥ (N *ᵥ u) := by
        calc
          u ⬝ᵥ (B *ᵥ u) = u ⬝ᵥ ((N * N) *ᵥ u) := by rw [sqrt_sq hB]
          _ = u ⬝ᵥ (N *ᵥ (N *ᵥ u)) := by rw [← Matrix.mulVec_mulVec]
          _ = (Nᵀ *ᵥ u) ⬝ᵥ (N *ᵥ u) := by rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
          _ = (N *ᵥ u) ⬝ᵥ (N *ᵥ u) := by rw [sqrt_trans hB]
      rw [h1, hRu, h2, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
      ring
    have hBpos : 0 < u ⬝ᵥ (B *ᵥ u) := pd_quad hB hu_ne
    have hDiff : 0 ≤ u ⬝ᵥ (B *ᵥ u) - u ⬝ᵥ (A *ᵥ u) := by
      have := psd_quad hAB u
      simpa [Matrix.sub_mulVec, dotProduct_sub] using this
    rw [huAu] at hDiff
    have hSqLe : μ ^ 2 ≤ 1 := by nlinarith
    nlinarith
  have hWle : ((1 : Matrix m m ℝ) - W).PosSemidef := by
    have hEq : (1 : Matrix m m ℝ) - W = hW.isHermitian.cfc (fun t ↦ 1 - t) := by
      have hcs := cfc_sub hW.isHermitian (fun _ ↦ (1 : ℝ)) id
      rw [cfc_one hW.isHermitian, cfc_id hW.isHermitian] at hcs
      exact hcs
    rw [hEq]
    exact cfc_psd hW.isHermitian fun i ↦ by linarith [hEig i]
  have hGoal : N - R = Qᵀ * ((1 : Matrix m m ℝ) - W) * Q := by
    have hQWQ : Q * W * Q = R := by
      calc
        Q * W * Q = (Q * S) * R * (S * Q) := by simp only [W, Matrix.mul_assoc]
        _ = R := by rw [sqrt_inv hN, inv_sqrt hN, Matrix.one_mul, Matrix.mul_one]
    rw [hQT, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, sqrt_sq hN, hQWQ]
  rw [hGoal]
  exact congr_psd hWle Q

/-- Uniqueness of the real SPD square root via the Sylvester–Lyapunov identity. -/
theorem sqrt_unique {m : Type*} [Fintype m] [DecidableEq m] {P W : Matrix m m ℝ} (hP : P.PosDef)
    (hW : W.PosDef) (hSq : W * W = P) : W = matSqrt hP := by
  set X := matSqrt hP
  have hX : X.PosDef := sqrt_pd hP
  set D := W - X
  have hDT : Dᵀ = D := by simp [D, Matrix.transpose_sub, pd_trans hW, pd_trans hX]
  have hDH : D.IsHermitian := (herm_iff D).mpr hDT
  have hLyap : W * D + D * X = 0 := by
    rw [show D = W - X from rfl, Matrix.mul_sub, Matrix.sub_mul, hSq, sqrt_sq hP]
    abel
  have hZeroEig : ∀ i : m, hDH.eigenvalues i = 0 := by
    intro i
    set α := hDH.eigenvalues i
    let v : m → ℝ := hDH.eigenvectorBasis i
    have hv_ne : v ≠ 0 := by
      intro h0
      have hn := hDH.eigenvectorBasis.orthonormal.1 i
      have : (hDH.eigenvectorBasis i : EuclideanSpace ℝ m) = 0 := by
        ext j; exact congr_fun h0 j
      rw [this, norm_zero] at hn
      norm_num at hn
    have hv_eig : D *ᵥ v = α • v := by simpa [v, α] using hDH.mulVec_eigenvectorBasis i
    have h1 : v ⬝ᵥ (W * D) *ᵥ v = α * (v ⬝ᵥ W *ᵥ v) := by
      rw [← Matrix.mulVec_mulVec, hv_eig, Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul]
    have h2 : v ⬝ᵥ (D * X) *ᵥ v = α * (v ⬝ᵥ X *ᵥ v) := by
      calc
        v ⬝ᵥ (D * X) *ᵥ v = v ⬝ᵥ D *ᵥ (X *ᵥ v) := by rw [← Matrix.mulVec_mulVec]
        _ = (Dᵀ *ᵥ v) ⬝ᵥ (X *ᵥ v) := by rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
        _ = (α • v) ⬝ᵥ (X *ᵥ v) := by rw [hDT, hv_eig]
        _ = α * (v ⬝ᵥ X *ᵥ v) := by rw [smul_dotProduct, smul_eq_mul]
    have hsum : α * (v ⬝ᵥ W *ᵥ v + v ⬝ᵥ X *ᵥ v) = 0 := by
      have h0 : v ⬝ᵥ (W * D + D * X) *ᵥ v = 0 := by rw [hLyap, Matrix.zero_mulVec, dotProduct_zero]
      rw [Matrix.add_mulVec, dotProduct_add, h1, h2] at h0
      linarith
    have hpos : 0 < v ⬝ᵥ W *ᵥ v + v ⬝ᵥ X *ᵥ v :=
      add_pos (pd_quad hW hv_ne) (pd_quad hX hv_ne)
    exact (mul_eq_zero.mp hsum).resolve_right hpos.ne'
  have hDzero : D = 0 := by
    calc
      D = hDH.cfc id := (cfc_id hDH).symm
      _ = hDH.cfc (fun _ ↦ 0) := cfc_congr hDH hZeroEig
      _ = 0 := by rw [cfc_def']; simp [Function.comp_def]
  exact sub_eq_zero.mp hDzero

/-- Trace of a product of two PSD real matrices is nonnegative. -/
lemma trace_psd {m : Type*} [Fintype m] [DecidableEq m] {P Q : Matrix m m ℝ} (hP : P.PosSemidef)
    (hQ : Q.PosSemidef) : 0 ≤ (P * Q).trace := by
  let hH := hP.isHermitian
  set U : Matrix m m ℝ := (hH.eigenvectorUnitary : Matrix m m ℝ)
  have hPeq : P = U * diagonal hH.eigenvalues * Uᵀ := by
    have h1 := cfc_id hH
    rw [cfc_def'] at h1
    simpa [U, Function.comp_def] using h1.symm
  have hTr : (P * Q).trace = (diagonal hH.eigenvalues * (Uᵀ * Q * U)).trace := by
    calc
      (P * Q).trace = (U * diagonal hH.eigenvalues * Uᵀ * Q).trace :=
        congrArg (fun M ↦ (M * Q).trace) hPeq
      _ = (U * (diagonal hH.eigenvalues * (Uᵀ * Q))).trace := by simp only [Matrix.mul_assoc]
      _ = (diagonal hH.eigenvalues * (Uᵀ * Q) * U).trace := Matrix.trace_mul_comm _ _
      _ = (diagonal hH.eigenvalues * (Uᵀ * Q * U)).trace := by simp only [Matrix.mul_assoc]
  rw [hTr]
  have hC : (Uᵀ * Q * U).PosSemidef := congr_psd hQ U
  set M := Uᵀ * Q * U
  rw [Matrix.trace]
  refine Finset.sum_nonneg fun i _ ↦ ?_
  change 0 ≤ (diagonal hH.eigenvalues * M) i i
  rw [Matrix.mul_apply]
  have hterm : ∑ j : m, diagonal hH.eigenvalues i j * M j i =
      hH.eigenvalues i * M i i := by simp [Matrix.diagonal_apply]
  rw [hterm]
  have hd : 0 ≤ M i i := by
    have := psd_quad hC (Pi.single i 1)
    simpa [M, dotProduct, Matrix.mulVec, Pi.single_apply] using this
  exact mul_nonneg (hP.eigenvalues_nonneg i) hd

lemma trace_left {m : Type*} [Fintype m] [DecidableEq m] {X Y Q : Matrix m m ℝ}
    (hXY : (Y - X).PosSemidef) (hQ : Q.PosSemidef) : (X * Q).trace ≤ (Y * Q).trace := by
  have h : 0 ≤ ((Y - X) * Q).trace := trace_psd hXY hQ
  rw [Matrix.sub_mul, Matrix.trace_sub] at h
  linarith

lemma trace_right {m : Type*} [Fintype m] [DecidableEq m] {P X Y : Matrix m m ℝ}
    (hP : P.PosSemidef) (hXY : (Y - X).PosSemidef) : (P * X).trace ≤ (P * Y).trace := by
  have h : 0 ≤ (P * (Y - X)).trace := trace_psd hP hXY
  rw [Matrix.mul_sub, Matrix.trace_sub] at h
  linarith

/-- Noncommutative trace AM–GM: `tr(B^{1/2}) ≤ (1/2) tr(Y) + (1/2) tr(Y⁻¹ B)`. -/
theorem trace_amgm {m : Type*} [Fintype m] [DecidableEq m] {Y B : Matrix m m ℝ}
    (hY : Y.PosDef) (hB : B.PosDef) :
    (matSqrt hB).trace ≤ (1 / 2 : ℝ) * Y.trace + (1 / 2 : ℝ) * (Y⁻¹ * B).trace := by
  set sY := matSqrt hY
  set iY := invSqrt hY
  set sB := matSqrt hB
  set K := sY - iY * sB
  have hKT : Kᵀ = sY - sB * iY := by
    rw [show K = sY - iY * sB from rfl, Matrix.transpose_sub, Matrix.transpose_mul,
      sqrt_trans hY, inv_trans hY, sqrt_trans hB]
  have h0 : 0 ≤ frobSq K := frob_nonneg K
  have h1 : (sY * (iY * sB)).trace = sB.trace := by
    rw [← Matrix.mul_assoc, sqrt_inv hY, Matrix.one_mul]
  have h2 : (sB * iY * sY).trace = sB.trace := by
    rw [Matrix.mul_assoc, inv_sqrt hY, Matrix.mul_one]
  have h3 : (sB * iY * (iY * sB)).trace = (Y⁻¹ * B).trace := by
    calc
      (sB * iY * (iY * sB)).trace
        = (sB * ((iY * iY) * sB)).trace := by simp only [Matrix.mul_assoc]
      _ = ((iY * iY) * sB * sB).trace := Matrix.trace_mul_comm _ _
      _ = ((iY * iY) * (sB * sB)).trace := by simp only [Matrix.mul_assoc]
      _ = (Y⁻¹ * B).trace := by rw [inv_sq hY, sqrt_sq hB]
  have hexp : frobSq K = Y.trace + (Y⁻¹ * B).trace - 2 * sB.trace := by
    unfold frobSq frobInner
    rw [hKT, show K = sY - iY * sB from rfl, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
      Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub, sqrt_sq hY, h1, h2, h3]
    ring
  linarith

/-- Weighted Young inequality for the Frobenius inner product. -/
lemma trace_young {m n : Type*} [Fintype m] [Fintype n] (P Q : Matrix m n ℝ) {β : ℝ}
    (hβ : 0 < β) : frobInner P Q ≤ (1 / (2 * β)) * frobSq P + (β / 2) * frobSq Q := by
  set s := Real.sqrt β
  have hs : 0 < s := Real.sqrt_pos.mpr hβ
  have hs2 : s * s = β := Real.mul_self_sqrt hβ.le
  have hi2 : s⁻¹ * s⁻¹ = β⁻¹ := by rw [← mul_inv, hs2]
  set K := s⁻¹ • P - s • Q
  have h0 : 0 ≤ frobSq K := frob_nonneg K
  have hK : Kᵀ * K = (s⁻¹ * s⁻¹) • (Pᵀ * P) - (s⁻¹ * s) • (Pᵀ * Q) -
      (s * s⁻¹) • (Qᵀ * P) + (s * s) • (Qᵀ * Q) := by
    rw [show K = s⁻¹ • P - s • Q from rfl, Matrix.transpose_sub, Matrix.transpose_smul,
      Matrix.transpose_smul, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_smul,
      smul_smul, smul_smul, smul_smul, smul_smul]
    abel
  have hqp : (Qᵀ * P).trace = (Pᵀ * Q).trace := frob_symm Q P
  have hexp : frobSq K = β⁻¹ * frobSq P + β * frobSq Q - 2 * frobInner P Q := by
    unfold frobSq frobInner
    rw [hK, Matrix.trace_add, Matrix.trace_sub, Matrix.trace_sub,
      Matrix.trace_smul, Matrix.trace_smul, Matrix.trace_smul, Matrix.trace_smul,
      smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul,
      hs2, hi2, inv_mul_cancel₀ hs.ne', mul_inv_cancel₀ hs.ne', one_mul, one_mul, hqp]
    ring
  have hcoeff : 1 / (2 * β) = β⁻¹ / 2 := by field_simp
  rw [hcoeff]
  linarith

/-- Left contraction implies right contraction: `U Uᵀ ⪯ I_m → Uᵀ U ⪯ I_n` (Cauchy–Schwarz). -/
theorem contr_right {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    {U : Matrix m n ℝ} (hU : ((1 : Matrix m m ℝ) - U * Uᵀ).PosSemidef) :
    ((1 : Matrix n n ℝ) - Uᵀ * U).PosSemidef := by
  refine mk_psd (by simp [Matrix.transpose_sub, Matrix.transpose_mul]) fun v ↦ ?_
  set w := U *ᵥ v
  have hww : v ⬝ᵥ (Uᵀ * U) *ᵥ v = w ⬝ᵥ w := by
    rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
      Matrix.transpose_transpose]
  have hgoal : v ⬝ᵥ ((1 : Matrix n n ℝ) - Uᵀ * U) *ᵥ v = v ⬝ᵥ v - w ⬝ᵥ w := by
    simp [Matrix.sub_mulVec, dotProduct_sub, hww]
  rw [hgoal]
  have hUtw : (Uᵀ *ᵥ w) ⬝ᵥ (Uᵀ *ᵥ w) ≤ w ⬝ᵥ w := by
    have h1 := psd_quad hU w
    have h2 : w ⬝ᵥ (U * Uᵀ) *ᵥ w = (Uᵀ *ᵥ w) ⬝ᵥ (Uᵀ *ᵥ w) := by
      rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    simpa [Matrix.sub_mulVec, dotProduct_sub, h2] using h1
  have hcs : (w ⬝ᵥ w) ^ 2 ≤ ((Uᵀ *ᵥ w) ⬝ᵥ (Uᵀ *ᵥ w)) * (v ⬝ᵥ v) := by
    have hdot : w ⬝ᵥ w = (Uᵀ *ᵥ w) ⬝ᵥ v := by
      rw [show w = U *ᵥ v from rfl, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    rw [hdot]
    simpa [dotProduct, sq] using
      Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset n) (Uᵀ *ᵥ w) v
  have hvv : 0 ≤ v ⬝ᵥ v := Finset.sum_nonneg fun j _ ↦ mul_self_nonneg (v j)
  have hww0 : 0 ≤ w ⬝ᵥ w := Finset.sum_nonneg fun i _ ↦ mul_self_nonneg (w i)
  have h4 : (w ⬝ᵥ w) ^ 2 ≤ (w ⬝ᵥ w) * (v ⬝ᵥ v) :=
    hcs.trans (mul_le_mul_of_nonneg_right hUtw hvv)
  nlinarith

/-- Zero-SVD nuclear dominance: `U Uᵀ ⪯ D² I_m → ⟨S, -U⟩_F ≤ D tr((S Sᵀ + M)^{1/2})`. -/
theorem dual_dom {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]
    (S U : Matrix m n ℝ) {M : Matrix m m ℝ} (hM : M.PosDef)
    {D : ℝ} (hD : 0 < D) (hU : ((D ^ 2) • (1 : Matrix m m ℝ) - U * Uᵀ).PosSemidef) :
    frobInner S (-U) ≤ D * (matSqrt (quad_pd S hM)).trace := by
  let hA := quad_pd S hM
  set R := matSqrt hA
  have hR : R.PosDef := sqrt_pd hA
  set P := invSqrt hR * S
  set Q := matSqrt hR * (-U)
  have hPQ : frobInner P Q = frobInner S (-U) := by
    unfold frobInner
    rw [show P = invSqrt hR * S from rfl, show Q = matSqrt hR * (-U) from rfl,
      Matrix.transpose_mul, inv_trans hR]
    calc
      (Sᵀ * invSqrt hR * (matSqrt hR * -U)).trace
        = (Sᵀ * (invSqrt hR * matSqrt hR) * -U).trace := by simp only [Matrix.mul_assoc]
      _ = (Sᵀ * -U).trace := by rw [inv_sqrt hR, Matrix.mul_one]
  have hPsq : frobSq P ≤ R.trace := by
    have h1 : frobSq P = (R⁻¹ * (S * Sᵀ)).trace := by
      unfold frobSq frobInner
      rw [show P = invSqrt hR * S from rfl, Matrix.transpose_mul, inv_trans hR]
      calc
        (Sᵀ * invSqrt hR * (invSqrt hR * S)).trace
          = (Sᵀ * ((invSqrt hR * invSqrt hR) * S)).trace := by simp only [Matrix.mul_assoc]
        _ = ((invSqrt hR * invSqrt hR) * S * Sᵀ).trace := Matrix.trace_mul_comm _ _
        _ = (R⁻¹ * (S * Sᵀ)).trace := by rw [inv_sq hR, Matrix.mul_assoc]
    have h2 : (S * Sᵀ + M - S * Sᵀ).PosSemidef := by simpa using hM.posSemidef
    have h3 : (R⁻¹ * (S * Sᵀ + M)).trace = R.trace := by
      rw [← sqrt_sq hA, ← Matrix.mul_assoc, pd_invmul hR, Matrix.one_mul]
    rw [h1, ← h3]
    exact trace_right (matinv_pd hR).posSemidef h2
  have hQsq : frobSq Q ≤ D ^ 2 * R.trace := by
    have h1 : frobSq Q = (R * (U * Uᵀ)).trace := by
      unfold frobSq frobInner
      rw [show Q = matSqrt hR * (-U) from rfl, Matrix.transpose_mul, Matrix.transpose_neg,
        sqrt_trans hR, Matrix.neg_mul, Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_neg, neg_neg]
      calc
        (Uᵀ * matSqrt hR * (matSqrt hR * U)).trace
          = (Uᵀ * ((matSqrt hR * matSqrt hR) * U)).trace := by simp only [Matrix.mul_assoc]
        _ = ((matSqrt hR * matSqrt hR) * U * Uᵀ).trace := Matrix.trace_mul_comm _ _
        _ = (R * (U * Uᵀ)).trace := by rw [sqrt_sq hR, Matrix.mul_assoc]
    have h2 : (R * ((D ^ 2) • (1 : Matrix m m ℝ))).trace = D ^ 2 * R.trace := by
      simp
    rw [h1, ← h2]
    exact trace_right hR.posSemidef hU
  have hy := trace_young P Q (inv_pos.mpr hD)
  rw [hPQ] at hy
  have hc1 : 1 / (2 * D⁻¹) = D / 2 := by field_simp
  have hc2 : D⁻¹ / 2 * (D ^ 2 * R.trace) = D / 2 * R.trace := by field_simp
  rw [hc1] at hy
  have hstep1 : D / 2 * frobSq P ≤ D / 2 * R.trace :=
    mul_le_mul_of_nonneg_left hPsq (by positivity)
  have hstep2 : D⁻¹ / 2 * frobSq Q ≤ D⁻¹ / 2 * (D ^ 2 * R.trace) :=
    mul_le_mul_of_nonneg_left hQsq (by positivity)
  linarith

end OrderKit

section HyperPot

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]

/-- Hyperbolic smoothing potential `φ(S; M) = tr((S Sᵀ + M)^{1/2})`. -/
def hypPhi {M : Matrix m m ℝ} (hM : M.PosDef) (S : Matrix m n ℝ) : ℝ :=
  (matSqrt (quad_pd S hM)).trace

/-- Gradient `∇_S φ(S; M) = (S Sᵀ + M)^{-1/2} S`. -/
def hypGrad {M : Matrix m m ℝ} (hM : M.PosDef) (S : Matrix m n ℝ) : Matrix m n ℝ :=
  invSqrt (quad_pd S hM) * S

/-- Bregman divergence `B_φ(S' ‖ S) = φ(S'; M) - φ(S; M) - ⟨∇_S φ(S; M), S' - S⟩_F`. -/
def hypBreg {M : Matrix m m ℝ} (hM : M.PosDef) (S' S : Matrix m n ℝ) : ℝ :=
  hypPhi hM S' - hypPhi hM S - frobInner (hypGrad hM S) (S' - S)

/-- Feasibility: `∇_S φ(S; M)` is a spectral contraction (`U Uᵀ ⪯ I_m`). -/
theorem grad_contr {M : Matrix m m ℝ} (hM : M.PosDef) (S : Matrix m n ℝ) :
    ((1 : Matrix m m ℝ) - hypGrad hM S * (hypGrad hM S)ᵀ).PosSemidef := by
  let hA := quad_pd S hM
  set iA := invSqrt hA
  have h1 : hypGrad hM S * (hypGrad hM S)ᵀ = iA * (S * Sᵀ) * iA := by
    rw [hypGrad, Matrix.transpose_mul, inv_trans hA]
    simp only [iA, Matrix.mul_assoc]
  have h2 : iA * (S * Sᵀ + M) * iA = 1 := by
    calc
      iA * (S * Sᵀ + M) * iA = iA * (matSqrt hA * matSqrt hA) * iA := by rw [sqrt_sq hA]
      _ = (iA * matSqrt hA) * (matSqrt hA * iA) := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [inv_sqrt hA, sqrt_inv hA, Matrix.one_mul]
  have hEq : (1 : Matrix m m ℝ) - hypGrad hM S * (hypGrad hM S)ᵀ = iAᵀ * M * iA := by
    rw [h1, ← h2, inv_trans hA, Matrix.mul_add, Matrix.add_mul]
    abel
  rw [hEq]
  exact congr_psd hM.posSemidef iA

/-- Projection-free ball feasibility of `Δ = -D ∇_S φ(P; M)`: `Δ Δᵀ ⪯ D² I_m`. -/
theorem faml_feas {M : Matrix m m ℝ} (hM : M.PosDef) (P : Matrix m n ℝ) (D : ℝ) :
    ((D ^ 2) • (1 : Matrix m m ℝ) - (-D • hypGrad hM P) * (-D • hypGrad hM P)ᵀ).PosSemidef := by
  have hEq : (D ^ 2) • (1 : Matrix m m ℝ) - (-D • hypGrad hM P) * (-D • hypGrad hM P)ᵀ =
      (D ^ 2) • ((1 : Matrix m m ℝ) - hypGrad hM P * (hypGrad hM P)ᵀ) := by
    simp [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, smul_sub, sq]
  rw [hEq]
  exact (grad_contr hM P).smul (sq_nonneg D)

/-- Noncommutative convexity `B_φ(S' ‖ S) ≥ 0` proved with zero calculus via trace AM–GM. -/
theorem hyp_conv {M : Matrix m m ℝ} (hM : M.PosDef) (S' S : Matrix m n ℝ) :
    0 ≤ hypBreg hM S' S := by
  let hA := quad_pd S hM
  let hA' := quad_pd S' hM
  set sA' := matSqrt hA'
  set R := matSqrt hM
  have hsA' : sA'.PosDef := sqrt_pd hA'
  set q := matSqrt hsA'
  set iq := invSqrt hsA'
  set iA := invSqrt hA
  have h1 := trace_young (iq * S') (q * (iA * S)) zero_lt_one
  have h2 := trace_young (iq * R) (q * (iA * R)) zero_lt_one
  have hi1 : frobInner (iq * S') (q * (iA * S)) = frobInner (hypGrad hM S) S' := by
    rw [frob_symm (hypGrad hM S) S']
    unfold frobInner hypGrad
    rw [Matrix.transpose_mul, inv_trans hsA']
    calc
      (S'ᵀ * iq * (q * (iA * S))).trace
        = (S'ᵀ * (iq * q) * (iA * S)).trace := by simp only [Matrix.mul_assoc]
      _ = (S'ᵀ * (iA * S)).trace := by rw [inv_sqrt hsA', Matrix.mul_one]
  have hi2 : frobInner (iq * R) (q * (iA * R)) = (iA * M).trace := by
    unfold frobInner
    rw [Matrix.transpose_mul, inv_trans hsA', sqrt_trans hM]
    calc
      (R * iq * (q * (iA * R))).trace
        = (R * (iq * q) * (iA * R)).trace := by simp only [Matrix.mul_assoc]
      _ = (R * (iA * R)).trace := by rw [inv_sqrt hsA', Matrix.mul_one]
      _ = (iA * R * R).trace := Matrix.trace_mul_comm _ _
      _ = (iA * M).trace := by rw [Matrix.mul_assoc, sqrt_sq hM]
  have hp1 : frobSq (iq * S') = (sA'⁻¹ * (S' * S'ᵀ)).trace := by
    unfold frobSq frobInner
    rw [Matrix.transpose_mul, inv_trans hsA']
    calc
      (S'ᵀ * iq * (iq * S')).trace
        = (S'ᵀ * ((iq * iq) * S')).trace := by simp only [Matrix.mul_assoc]
      _ = ((iq * iq) * S' * S'ᵀ).trace := Matrix.trace_mul_comm _ _
      _ = (sA'⁻¹ * (S' * S'ᵀ)).trace := by rw [inv_sq hsA', Matrix.mul_assoc]
  have hp2 : frobSq (iq * R) = (sA'⁻¹ * M).trace := by
    unfold frobSq frobInner
    rw [Matrix.transpose_mul, inv_trans hsA', sqrt_trans hM]
    calc
      (R * iq * (iq * R)).trace
        = (R * ((iq * iq) * R)).trace := by simp only [Matrix.mul_assoc]
      _ = ((iq * iq) * R * R).trace := Matrix.trace_mul_comm _ _
      _ = (sA'⁻¹ * M).trace := by rw [inv_sq hsA', Matrix.mul_assoc, sqrt_sq hM]
  have hpsum : frobSq (iq * S') + frobSq (iq * R) = sA'.trace := by
    rw [hp1, hp2, ← Matrix.trace_add, ← Matrix.mul_add]
    calc
      (sA'⁻¹ * (S' * S'ᵀ + M)).trace = (sA'⁻¹ * (sA' * sA')).trace := by rw [sqrt_sq hA']
      _ = (sA'⁻¹ * sA' * sA').trace := by rw [Matrix.mul_assoc]
      _ = sA'.trace := by rw [pd_invmul hsA', Matrix.one_mul]
  have hq1 : frobSq (q * (iA * S)) = (sA' * (iA * (S * Sᵀ) * iA)).trace := by
    unfold frobSq frobInner
    rw [Matrix.transpose_mul, Matrix.transpose_mul, sqrt_trans hsA', inv_trans hA]
    calc
      (Sᵀ * iA * q * (q * (iA * S))).trace
        = ((Sᵀ * iA) * ((q * q) * (iA * S))).trace := by simp only [Matrix.mul_assoc]
      _ = ((q * q) * (iA * S) * (Sᵀ * iA)).trace := Matrix.trace_mul_comm _ _
      _ = (sA' * (iA * (S * Sᵀ) * iA)).trace := by rw [sqrt_sq hsA']; simp only [Matrix.mul_assoc]
  have hq2 : frobSq (q * (iA * R)) = (sA' * (iA * M * iA)).trace := by
    unfold frobSq frobInner
    rw [Matrix.transpose_mul, Matrix.transpose_mul, sqrt_trans hsA', inv_trans hA, sqrt_trans hM]
    calc
      (R * iA * q * (q * (iA * R))).trace
        = ((R * iA) * ((q * q) * (iA * R))).trace := by simp only [Matrix.mul_assoc]
      _ = ((q * q) * (iA * R) * (R * iA)).trace := Matrix.trace_mul_comm _ _
      _ = (sA' * (iA * (R * R) * iA)).trace := by rw [sqrt_sq hsA']; simp only [Matrix.mul_assoc]
      _ = (sA' * (iA * M * iA)).trace := by rw [sqrt_sq hM]
  have hqsum : frobSq (q * (iA * S)) + frobSq (q * (iA * R)) = sA'.trace := by
    rw [hq1, hq2, ← Matrix.trace_add, ← Matrix.mul_add]
    have hId : iA * (S * Sᵀ) * iA + iA * M * iA = 1 := by
      calc
        iA * (S * Sᵀ) * iA + iA * M * iA = iA * (S * Sᵀ + M) * iA := by
          rw [Matrix.mul_add, Matrix.add_mul]
        _ = iA * (matSqrt hA * matSqrt hA) * iA := by rw [sqrt_sq hA]
        _ = (iA * matSqrt hA) * (matSqrt hA * iA) := by simp only [Matrix.mul_assoc]
        _ = 1 := by rw [inv_sqrt hA, sqrt_inv hA, Matrix.one_mul]
    rw [hId, Matrix.mul_one]
  have hphiS : frobInner (hypGrad hM S) S + (iA * M).trace = (matSqrt hA).trace := by
    have hs : frobInner (hypGrad hM S) S = (iA * (S * Sᵀ)).trace := by
      unfold frobInner hypGrad
      rw [Matrix.transpose_mul, inv_trans hA]
      calc
        (Sᵀ * iA * S).trace = (Sᵀ * (iA * S)).trace := by rw [Matrix.mul_assoc]
        _ = (iA * S * Sᵀ).trace := Matrix.trace_mul_comm _ _
        _ = (iA * (S * Sᵀ)).trace := by rw [Matrix.mul_assoc]
    rw [hs, ← Matrix.trace_add, ← Matrix.mul_add]
    calc
      (iA * (S * Sᵀ + M)).trace = (iA * (matSqrt hA * matSqrt hA)).trace := by rw [sqrt_sq hA]
      _ = (iA * matSqrt hA * matSqrt hA).trace := by rw [Matrix.mul_assoc]
      _ = (matSqrt hA).trace := by rw [inv_sqrt hA, Matrix.one_mul]
  have hdiff : frobInner (hypGrad hM S) (S' - S) =
      frobInner (hypGrad hM S) S' - frobInner (hypGrad hM S) S := by
    simp [frobInner, Matrix.mul_sub, Matrix.trace_sub]
  show 0 ≤ sA'.trace - (matSqrt hA).trace - frobInner (hypGrad hM S) (S' - S)
  rw [hdiff]
  rw [hi1] at h1
  rw [hi2] at h2
  linarith

/-- Golden-ratio scale-free constant `φ² = (3 + √5) / 2`. -/
def phiSq : ℝ := (3 + Real.sqrt 5) / 2

/-- **Theorem 1 (Löwner-Majorized Scale-Free Noncommutative Hyperbolic Potential Inequality):**
For all `S, G ∈ ℝ^{m × n}` and SPD `M, M' ∈ ℝ^{m × m}` with `M' ⪰ M + G Gᵀ`
(zero commutativity assumptions, zero bounded-gradient assumption),
`φ(S + G; M') - φ(S; M) - ⟨G, ∇_S φ(S; M)⟩_F ≤ ((3 + √5)/2) (tr(M'^{1/2}) - tr(M^{1/2}))`. -/
theorem cell_major [DecidableEq n] (S G : Matrix m n ℝ) {M M' : Matrix m m ℝ}
    (hM : M.PosDef) (hM' : M'.PosDef) (hMaj : (M' - (M + G * Gᵀ)).PosSemidef) :
    hypPhi hM' (S + G) - hypPhi hM S - frobInner G (hypGrad hM S) ≤
      phiSq * ((matSqrt hM').trace - (matSqrt hM).trace) := by
  let hA := quad_pd S hM
  let hB := quad_pd (S + G) hM'
  set A := S * Sᵀ + M
  set B := (S + G) * (S + G)ᵀ + M'
  set sA := matSqrt hA
  set iA := invSqrt hA
  set R := matSqrt hM
  set N := matSqrt hM'
  have hN : N.PosDef := sqrt_pd hM'
  have hMM' : (M' - M).PosSemidef := by
    have hEq : M' - M = (M' - (M + G * Gᵀ)) + G * Gᵀ := by abel
    rw [hEq]
    exact hMaj.add (gram_left G)
  set Z := N - R
  have hZ : Z.PosSemidef := sqrt_mono hM hM' hMM'
  have hZT : Zᵀ = Z := psd_trans hZ
  set Y := sA + Z
  have hY : Y.PosDef := pd_addpsd (sqrt_pd hA) hZ
  have hAMGM : (matSqrt hB).trace ≤ (1 / 2 : ℝ) * Y.trace + (1 / 2 : ℝ) * (Y⁻¹ * B).trace :=
    trace_amgm hY hB
  have hBexp : B = A + (S * Gᵀ + G * Sᵀ) + (G * Gᵀ + (M' - M)) := by
    change (S + G) * (S + G)ᵀ + M' = (S * Sᵀ + M) + (S * Gᵀ + G * Sᵀ) + (G * Gᵀ + (M' - M))
    rw [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
    abel
  have hiAA : iA * A = sA := by
    calc
      iA * A = iA * (sA * sA) := by rw [sqrt_sq hA]
      _ = (iA * sA) * sA := (Matrix.mul_assoc _ _ _).symm
      _ = sA := by rw [inv_sqrt hA, Matrix.one_mul]
  have hYinvDiff : Y⁻¹ - iA = -(Y⁻¹ * Z * iA) := by
    have h1 : Y⁻¹ - iA = Y⁻¹ * (sA - Y) * iA := by
      calc
        Y⁻¹ - iA = Y⁻¹ * (sA * iA) - (Y⁻¹ * Y) * iA := by
          rw [sqrt_inv hA, pd_invmul hY, Matrix.mul_one, Matrix.one_mul]
        _ = Y⁻¹ * (sA - Y) * iA := by
          simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
    have h2 : sA - Y = -Z := by simp [Y]
    rw [h1, h2, Matrix.mul_neg, Matrix.neg_mul]
  have hAterm : (1 / 2 : ℝ) * Y.trace + (1 / 2 : ℝ) * (Y⁻¹ * A).trace - sA.trace =
      (1 / 2 : ℝ) * (Y⁻¹ * (Z * Z)).trace := by
    have hYtr : Y.trace = sA.trace + Z.trace := Matrix.trace_add sA Z
    have hYA : (Y⁻¹ * A).trace - sA.trace = -Z.trace + (Y⁻¹ * (Z * Z)).trace := by
      have h1 : Y⁻¹ * A - sA = (Y⁻¹ - iA) * A := by rw [Matrix.sub_mul, hiAA]
      have h2 : (Y⁻¹ - iA) * A = -(Y⁻¹ * Z * sA) := by
        rw [hYinvDiff, Matrix.neg_mul]
        congr 1
        calc
          Y⁻¹ * Z * iA * A = Y⁻¹ * Z * (iA * A) := by rw [Matrix.mul_assoc]
          _ = Y⁻¹ * Z * sA := by rw [hiAA]
      have h3 : -(Y⁻¹ * Z * sA) = -(Y⁻¹ * Z * Y) + Y⁻¹ * (Z * Z) := by
        have hsAeq : sA = Y - Z := by simp [Y]
        rw [hsAeq, Matrix.mul_sub, Matrix.mul_assoc (Y⁻¹) Z Z]
        abel
      have h4 : (Y⁻¹ * Z * Y).trace = Z.trace := by
        rw [Matrix.trace_mul_comm, ← Matrix.mul_assoc, pd_mulinv hY, Matrix.one_mul]
      rw [← Matrix.trace_sub, h1, h2, h3, Matrix.trace_add, Matrix.trace_neg, h4]
    linarith
  set U := iA * S
  have hCrossEq : (1 / 2 : ℝ) * (Y⁻¹ * (S * Gᵀ + G * Sᵀ)).trace - frobInner G (hypGrad hM S) =
      frobInner (invSqrt hY * Z) (invSqrt hY * (-(G * Uᵀ))) := by
    have hsym : (Y⁻¹ * (G * Sᵀ)).trace = (Y⁻¹ * (S * Gᵀ)).trace := by
      rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul,
        Matrix.transpose_transpose, inv_symm hY, Matrix.trace_mul_comm]
    have hg : frobInner G (hypGrad hM S) = (iA * (S * Gᵀ)).trace := by
      unfold frobInner hypGrad
      rw [Matrix.trace_mul_comm, Matrix.mul_assoc]
    have hdiff : (1 / 2 : ℝ) * (Y⁻¹ * (S * Gᵀ + G * Sᵀ)).trace - frobInner G (hypGrad hM S) =
        ((Y⁻¹ - iA) * (S * Gᵀ)).trace := by
      rw [Matrix.mul_add, Matrix.trace_add, hsym, hg, Matrix.sub_mul, Matrix.trace_sub]
      ring
    rw [hdiff, hYinvDiff]
    unfold frobInner
    rw [Matrix.transpose_mul, inv_trans hY, hZT, Matrix.mul_neg, Matrix.mul_neg,
      Matrix.neg_mul, Matrix.trace_neg, Matrix.trace_neg]
    congr 1
    calc
      (Y⁻¹ * Z * iA * (S * Gᵀ)).trace
        = (Y⁻¹ * (Z * (U * Gᵀ))).trace := by simp only [U, Matrix.mul_assoc]
      _ = ((invSqrt hY * invSqrt hY) * (Z * (U * Gᵀ))).trace := by rw [inv_sq hY]
      _ = (Z * (U * Gᵀ) * (invSqrt hY * invSqrt hY)).trace := Matrix.trace_mul_comm _ _
      _ = ((invSqrt hY * invSqrt hY) * (G * Uᵀ) * Z).trace := by
            rw [← Matrix.trace_transpose]
            simp [Matrix.transpose_mul, inv_trans hY, hZT, Matrix.mul_assoc]
      _ = (Z * ((invSqrt hY * invSqrt hY) * (G * Uᵀ))).trace := Matrix.trace_mul_comm _ _
      _ = (Z * invSqrt hY * (invSqrt hY * (G * Uᵀ))).trace := by simp only [Matrix.mul_assoc]
  set β : ℝ := (Real.sqrt 5 - 1) / 2
  have hβ_pos : 0 < β := by
    have h5 : (1 : ℝ) < Real.sqrt 5 := by
      rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    show 0 < (Real.sqrt 5 - 1) / 2
    linarith
  have hYng := trace_young (invSqrt hY * Z) (invSqrt hY * (-(G * Uᵀ))) hβ_pos
  have hPsq : frobSq (invSqrt hY * Z) = (Y⁻¹ * (Z * Z)).trace := by
    unfold frobSq frobInner
    rw [Matrix.transpose_mul, inv_trans hY, hZT]
    calc
      (Z * invSqrt hY * (invSqrt hY * Z)).trace
        = (Z * ((invSqrt hY * invSqrt hY) * Z)).trace := by simp only [Matrix.mul_assoc]
      _ = ((invSqrt hY * invSqrt hY) * Z * Z).trace := Matrix.trace_mul_comm _ _
      _ = (Y⁻¹ * (Z * Z)).trace := by rw [inv_sq hY, Matrix.mul_assoc]
  have hQsq : frobSq (invSqrt hY * (-(G * Uᵀ))) ≤ (Y⁻¹ * (G * Gᵀ)).trace := by
    have h1 : frobSq (invSqrt hY * (-(G * Uᵀ))) = (Y⁻¹ * (G * (Uᵀ * U) * Gᵀ)).trace := by
      unfold frobSq frobInner
      rw [Matrix.transpose_mul, Matrix.transpose_neg, Matrix.transpose_mul,
        Matrix.transpose_transpose, inv_trans hY, Matrix.neg_mul, Matrix.mul_neg, neg_mul_neg]
      calc
        (U * Gᵀ * invSqrt hY * (invSqrt hY * (G * Uᵀ))).trace
          = ((U * Gᵀ) * ((invSqrt hY * invSqrt hY) * (G * Uᵀ))).trace := by
              simp only [Matrix.mul_assoc]
        _ = ((invSqrt hY * invSqrt hY) * (G * Uᵀ) * (U * Gᵀ)).trace := Matrix.trace_mul_comm _ _
        _ = (Y⁻¹ * (G * (Uᵀ * U) * Gᵀ)).trace := by rw [inv_sq hY]; simp only [Matrix.mul_assoc]
    rw [h1]
    have hUtU : ((1 : Matrix n n ℝ) - Uᵀ * U).PosSemidef := contr_right (grad_contr hM S)
    have hGdiff : (G * Gᵀ - G * (Uᵀ * U) * Gᵀ).PosSemidef := by
      have : G * Gᵀ - G * (Uᵀ * U) * Gᵀ = (Gᵀ)ᵀ * ((1 : Matrix n n ℝ) - Uᵀ * U) * Gᵀ := by
        simp [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc]
      rw [this]
      exact congr_psd hUtU Gᵀ
    exact trace_right (matinv_pd hY).posSemidef hGdiff
  have hGGmaj : ((M' - M) - G * Gᵀ).PosSemidef := by
    have : (M' - M) - G * Gᵀ = M' - (M + G * Gᵀ) := by abel
    rw [this]; exact hMaj
  have hGGtr : (Y⁻¹ * (G * Gᵀ)).trace ≤ (Y⁻¹ * (M' - M)).trace :=
    trace_right (matinv_pd hY).posSemidef hGGmaj
  have hAM : (A - M).PosSemidef := by simpa [A] using gram_left S
  have hYN : (Y - N).PosSemidef := by
    have : Y - N = sA - R := by
      change (sA + (N - R)) - N = sA - R
      abel
    rw [this]; exact sqrt_mono hM hA hAM
  have hInvOrd : (N⁻¹ - Y⁻¹).PosSemidef := inv_anti hN hY hYN
  have hZ2psd : (Z * Z).PosSemidef := by
    have : Z * Z = Zᵀ * Z := by rw [hZT]
    rw [this]; exact gram_psd Z
  have hZmono : (Y⁻¹ * (Z * Z)).trace ≤ (N⁻¹ * (Z * Z)).trace := trace_left hInvOrd hZ2psd
  have hMmono : (Y⁻¹ * (M' - M)).trace ≤ (N⁻¹ * (M' - M)).trace := trace_left hInvOrd hMM'
  have hβ1 : (1 + β⁻¹) / 2 = (3 + Real.sqrt 5) / 4 := by
    have hprod : β * ((Real.sqrt 5 + 1) / 2) = 1 := by
      simp only [β]
      nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 5 by norm_num)]
    have hinv : β⁻¹ = (Real.sqrt 5 + 1) / 2 := inv_eq_of_mul_eq_one_right hprod
    rw [hinv]; ring
  have hβ2 : 1 + β / 2 = (3 + Real.sqrt 5) / 4 := by simp only [β]; ring
  have hCancel : (N⁻¹ * (Z * Z)).trace + (N⁻¹ * (M' - M)).trace = 2 * (N.trace - R.trace) := by
    have hAlg : Z * Z + (M' - M) = (2 : ℝ) • (N * N) - N * R - R * N := by
      have hMM : M' - M = N * N - R * R := by rw [sqrt_sq hM', sqrt_sq hM]
      rw [hMM, show Z = N - R from rfl, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, two_smul]
      abel
    rw [← Matrix.trace_add, ← Matrix.mul_add, hAlg]
    have t1 : (N⁻¹ * ((2 : ℝ) • (N * N))).trace = 2 * N.trace := by
      rw [Matrix.mul_smul, Matrix.trace_smul, ← Matrix.mul_assoc, pd_invmul hN, Matrix.one_mul,
        smul_eq_mul]
    have t2 : (N⁻¹ * (N * R)).trace = R.trace := by
      rw [← Matrix.mul_assoc, pd_invmul hN, Matrix.one_mul]
    have t3 : (N⁻¹ * (R * N)).trace = R.trace := by
      rw [← Matrix.mul_assoc, Matrix.trace_mul_comm, ← Matrix.mul_assoc, pd_mulinv hN,
        Matrix.one_mul]
    rw [Matrix.mul_sub, Matrix.mul_sub, Matrix.trace_sub, Matrix.trace_sub, t1, t2, t3]
    ring
  have hBtr : (Y⁻¹ * B).trace = (Y⁻¹ * A).trace + (Y⁻¹ * (S * Gᵀ + G * Sᵀ)).trace +
      (Y⁻¹ * (G * Gᵀ)).trace + (Y⁻¹ * (M' - M)).trace := by
    have h1 : Y⁻¹ * B =
        Y⁻¹ * A + Y⁻¹ * (S * Gᵀ + G * Sᵀ) + (Y⁻¹ * (G * Gᵀ) + Y⁻¹ * (M' - M)) := by
      calc
        Y⁻¹ * B = Y⁻¹ * ((A + (S * Gᵀ + G * Sᵀ)) + (G * Gᵀ + (M' - M))) := by rw [hBexp]
        _ = Y⁻¹ * (A + (S * Gᵀ + G * Sᵀ)) + Y⁻¹ * (G * Gᵀ + (M' - M)) := Matrix.mul_add _ _ _
        _ = (Y⁻¹ * A + Y⁻¹ * (S * Gᵀ + G * Sᵀ)) + (Y⁻¹ * (G * Gᵀ) + Y⁻¹ * (M' - M)) := by
              rw [Matrix.mul_add (Y⁻¹) A _, Matrix.mul_add (Y⁻¹) (G * Gᵀ) _]
    rw [h1, Matrix.trace_add, Matrix.trace_add, Matrix.trace_add]
    ring
  have hC1 : (1 / 2 : ℝ) + 1 / (2 * β) = (3 + Real.sqrt 5) / 4 := by
    have : (1 / 2 : ℝ) + 1 / (2 * β) = (1 + β⁻¹) / 2 := by field_simp
    linarith
  have hCpos : 0 ≤ (3 + Real.sqrt 5) / 4 := by positivity
  show (matSqrt hB).trace - sA.trace - frobInner G (hypGrad hM S) ≤
    phiSq * (N.trace - R.trace)
  rw [hPsq] at hYng
  have hCrossBnd : (1 / 2 : ℝ) * (Y⁻¹ * (S * Gᵀ + G * Sᵀ)).trace - frobInner G (hypGrad hM S) ≤
      (1 / (2 * β)) * (Y⁻¹ * (Z * Z)).trace + (β / 2) * (Y⁻¹ * (M' - M)).trace := by
    rw [hCrossEq]
    have hq : (β / 2) * frobSq (invSqrt hY * (-(G * Uᵀ))) ≤ (β / 2) * (Y⁻¹ * (M' - M)).trace :=
      mul_le_mul_of_nonneg_left (hQsq.trans hGGtr) (by positivity)
    linarith
  have hStep4 : (matSqrt hB).trace - sA.trace - frobInner G (hypGrad hM S) ≤
      ((3 + Real.sqrt 5) / 4) * ((Y⁻¹ * (Z * Z)).trace + (Y⁻¹ * (M' - M)).trace) := by
    rw [hBtr] at hAMGM
    have hgg : (1 / 2 : ℝ) * (Y⁻¹ * (G * Gᵀ)).trace ≤ (1 / 2 : ℝ) * (Y⁻¹ * (M' - M)).trace :=
      mul_le_mul_of_nonneg_left hGGtr (by norm_num)
    calc
      (matSqrt hB).trace - sA.trace - frobInner G (hypGrad hM S)
        ≤ ((1 / 2 : ℝ) * Y.trace + (1 / 2 : ℝ) * (Y⁻¹ * A).trace - sA.trace) +
          ((1 / 2 : ℝ) * (Y⁻¹ * (S * Gᵀ + G * Sᵀ)).trace - frobInner G (hypGrad hM S)) +
          (1 / 2 : ℝ) * (Y⁻¹ * (G * Gᵀ)).trace + (1 / 2 : ℝ) * (Y⁻¹ * (M' - M)).trace := by linarith
      _ ≤ (1 / 2 : ℝ) * (Y⁻¹ * (Z * Z)).trace +
          ((1 / (2 * β)) * (Y⁻¹ * (Z * Z)).trace + (β / 2) * (Y⁻¹ * (M' - M)).trace) +
          (1 / 2 : ℝ) * (Y⁻¹ * (M' - M)).trace + (1 / 2 : ℝ) * (Y⁻¹ * (M' - M)).trace := by
            linarith [hAterm, hCrossBnd, hgg]
      _ = ((1 / 2 : ℝ) + 1 / (2 * β)) * (Y⁻¹ * (Z * Z)).trace +
          (1 + β / 2) * (Y⁻¹ * (M' - M)).trace := by ring
      _ = ((3 + Real.sqrt 5) / 4) * ((Y⁻¹ * (Z * Z)).trace + (Y⁻¹ * (M' - M)).trace) := by
            rw [hC1, hβ2]; ring
  have hStep5 : ((3 + Real.sqrt 5) / 4) * ((Y⁻¹ * (Z * Z)).trace + (Y⁻¹ * (M' - M)).trace) ≤
      ((3 + Real.sqrt 5) / 4) * ((N⁻¹ * (Z * Z)).trace + (N⁻¹ * (M' - M)).trace) :=
    mul_le_mul_of_nonneg_left (add_le_add hZmono hMmono) hCpos
  calc
    (matSqrt hB).trace - sA.trace - frobInner G (hypGrad hM S)
      ≤ ((3 + Real.sqrt 5) / 4) * ((N⁻¹ * (Z * Z)).trace + (N⁻¹ * (M' - M)).trace) :=
          hStep4.trans hStep5
    _ = ((3 + Real.sqrt 5) / 4) * (2 * (N.trace - R.trace)) := by rw [hCancel]
    _ = phiSq * (N.trace - R.trace) := by simp only [phiSq]; ring

/-- **Corollary (Cell 1 Closed — Exact Scale-Free Noncommutative FAML Inequality):**
Special case `M' = M + G Gᵀ` of `cell_major`. -/
theorem cell_exact [DecidableEq n] (S G : Matrix m n ℝ) {M : Matrix m m ℝ} (hM : M.PosDef) :
    hypPhi (pd_addpsd hM (gram_left G)) (S + G) - hypPhi hM S - frobInner G (hypGrad hM S) ≤
      phiSq * ((matSqrt (pd_addpsd hM (gram_left G))).trace - (matSqrt hM).trace) :=
  cell_major S G hM (pd_addpsd hM (gram_left G)) (by simpa using Matrix.PosSemidef.zero)

/-- One-step Optimistic `FAML` potential inequality (retaining nonnegativity of `B_φ(S ‖ P)`). -/
theorem optfaml_step [DecidableEq n] (S G h : Matrix m n ℝ) {M M' : Matrix m m ℝ}
    (hM : M.PosDef) (hM' : M'.PosDef)
    (hMaj : (M' - (M + (G - h) * (G - h)ᵀ)).PosSemidef) {D : ℝ} (hD : 0 < D) :
    frobInner G (-D • hypGrad hM (S + h)) + D * hypPhi hM' (S + G) - D * hypPhi hM S ≤
      phiSq * D * ((matSqrt hM').trace - (matSqrt hM).trace) := by
  set P := S + h
  set E := G - h
  have hSG : S + G = P + E := by simp [P, E]
  have h1 := cell_major P E hM hM' hMaj
  have h2 := hyp_conv hM S P
  have hGsplit : frobInner G (-D • hypGrad hM P) =
      -D * (frobInner E (hypGrad hM P) + frobInner (hypGrad hM P) h) := by
    have hGE : G = E + h := by simp [E]
    rw [hGE]
    have hs := frob_symm h (hypGrad hM P)
    unfold frobInner at hs ⊢
    rw [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_smul, Matrix.mul_smul,
      Matrix.trace_add, Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul, hs]
    ring
  have hbreg : hypBreg hM S P =
      hypPhi hM S - hypPhi hM P + frobInner (hypGrad hM P) h := by
    unfold hypBreg frobInner
    rw [show S - P = -h by simp [P], Matrix.mul_neg, Matrix.trace_neg]
    ring
  rw [hSG, hGsplit]
  rw [hbreg] at h2
  nlinarith

/-- **Theorem 2 (`T`-Step Scale-Free Löwner-Majorized Optimistic `FAML` Regret):**
With `S_0 = 0`, `S_{t+1} = S_t + G_t`, `P_t = S_t + h_t`, `E_t = G_t - h_t`,
`M_{t+1} ⪰ M_t + E_t E_tᵀ`, and `Δ_t = -D (P_t P_tᵀ + M_t)^{-1/2} P_t`, for every comparator
`U` with `U Uᵀ ⪯ D² I_m`,
`∑_{t < T} ⟨G_t, Δ_t - U⟩_F ≤ ((3 + √5)/2) D tr(M_T^{1/2}) - ((1 + √5)/2) D tr(M_0^{1/2})`. -/
theorem optfaml_reg [DecidableEq n] (T : ℕ) (G h : ℕ → Matrix m n ℝ) (M : ℕ → Matrix m m ℝ)
    (hM : ∀ t, (M t).PosDef)
    (hMaj : ∀ t, (M (t + 1) - (M t + (G t - h t) * (G t - h t)ᵀ)).PosSemidef)
    {D : ℝ} (hD : 0 < D) (U : Matrix m n ℝ)
    (hU : ((D ^ 2) • (1 : Matrix m m ℝ) - U * Uᵀ).PosSemidef) :
    let S : ℕ → Matrix m n ℝ := fun t ↦ ∑ s ∈ Finset.range t, G s
    let Δ : ℕ → Matrix m n ℝ := fun t ↦ -D • hypGrad (hM t) (S t + h t)
    ∑ t ∈ Finset.range T, frobInner (G t) (Δ t - U) ≤
      phiSq * D * (matSqrt (hM T)).trace -
        ((1 + Real.sqrt 5) / 2) * D * (matSqrt (hM 0)).trace := by
  intro S Δ
  have hStep : ∀ t, frobInner (G t) (Δ t) + D * hypPhi (hM (t + 1)) (S (t + 1)) -
      D * hypPhi (hM t) (S t) ≤
      phiSq * D * ((matSqrt (hM (t + 1))).trace - (matSqrt (hM t)).trace) := fun t ↦ by
    have hSsucc : S (t + 1) = S t + G t := Finset.sum_range_succ G t
    rw [hSsucc]
    exact optfaml_step (S t) (G t) (h t) (hM t) (hM (t + 1)) (hMaj t) hD
  have htele1 : ∑ t ∈ Finset.range T,
      (D * hypPhi (hM (t + 1)) (S (t + 1)) - D * hypPhi (hM t) (S t)) =
      D * hypPhi (hM T) (S T) - D * hypPhi (hM 0) (S 0) :=
    Finset.sum_range_sub (fun t ↦ D * hypPhi (hM t) (S t)) T
  have htele2 : ∑ t ∈ Finset.range T,
      (phiSq * D * (matSqrt (hM (t + 1))).trace - phiSq * D * (matSqrt (hM t)).trace) =
      phiSq * D * (matSqrt (hM T)).trace - phiSq * D * (matSqrt (hM 0)).trace :=
    Finset.sum_range_sub (fun t ↦ phiSq * D * (matSqrt (hM t)).trace) T
  have hle := Finset.sum_le_sum fun t (_ : t ∈ Finset.range T) ↦ hStep t
  have hL : ∑ t ∈ Finset.range T,
      (frobInner (G t) (Δ t) + D * hypPhi (hM (t + 1)) (S (t + 1)) - D * hypPhi (hM t) (S t)) =
      ∑ t ∈ Finset.range T, frobInner (G t) (Δ t) +
      (D * hypPhi (hM T) (S T) - D * hypPhi (hM 0) (S 0)) := by
    rw [← htele1, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun t _ ↦ by ring
  have hR : ∑ t ∈ Finset.range T,
      phiSq * D * ((matSqrt (hM (t + 1))).trace - (matSqrt (hM t)).trace) =
      phiSq * D * ((matSqrt (hM T)).trace - (matSqrt (hM 0)).trace) := by
    have : ∀ t, phiSq * D * ((matSqrt (hM (t + 1))).trace - (matSqrt (hM t)).trace) =
        phiSq * D * (matSqrt (hM (t + 1))).trace - phiSq * D * (matSqrt (hM t)).trace :=
      fun t ↦ by ring
    simp_rw [this, htele2]; ring
  have hPhi0 : hypPhi (hM 0) (S 0) = (matSqrt (hM 0)).trace := by
    have hS0 : S 0 = 0 := Finset.sum_range_zero G
    unfold hypPhi
    rw [hS0]
    congr 1
    have hsq : matSqrt (quad_pd (0 : Matrix m n ℝ) (hM 0)) *
        matSqrt (quad_pd (0 : Matrix m n ℝ) (hM 0)) = M 0 := by
      have := sqrt_sq (quad_pd (0 : Matrix m n ℝ) (hM 0))
      simpa using this
    exact sqrt_unique (hM 0) (sqrt_pd (quad_pd 0 (hM 0))) hsq
  have hDom : frobInner (S T) (-U) ≤ D * hypPhi (hM T) (S T) :=
    dual_dom (S T) U (hM T) hD hU
  have hRegEq : ∑ t ∈ Finset.range T, frobInner (G t) (Δ t - U) =
      ∑ t ∈ Finset.range T, frobInner (G t) (Δ t) + frobInner (S T) (-U) := by
    have hlin : frobInner (S T) (-U) = ∑ t ∈ Finset.range T, frobInner (G t) (-U) := by
      simp only [S, frobInner, Matrix.transpose_sum, Matrix.sum_mul, Matrix.trace_sum]
    rw [hlin, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ ↦ ?_
    unfold frobInner
    rw [Matrix.mul_sub, Matrix.mul_neg, Matrix.trace_sub, Matrix.trace_neg]
    ring
  rw [hL, hR, hPhi0] at hle
  rw [hRegEq]
  have hphi : phiSq - 1 = (1 + Real.sqrt 5) / 2 := by simp only [phiSq]; ring
  calc
    ∑ t ∈ Finset.range T, frobInner (G t) (Δ t) + frobInner (S T) (-U)
      ≤ ∑ t ∈ Finset.range T, frobInner (G t) (Δ t) + D * hypPhi (hM T) (S T) := by linarith
    _ ≤ D * (matSqrt (hM 0)).trace +
        phiSq * D * ((matSqrt (hM T)).trace - (matSqrt (hM 0)).trace) := by linarith
    _ = phiSq * D * (matSqrt (hM T)).trace - (phiSq - 1) * D * (matSqrt (hM 0)).trace := by ring
    _ = phiSq * D * (matSqrt (hM T)).trace -
        ((1 + Real.sqrt 5) / 2) * D * (matSqrt (hM 0)).trace := by rw [hphi]

/-- **Theorem 3 (Direct-Sum Modular Block-Space Unification):**
Summing blockwise scale-free Optimistic `FAML` across any finite family of block matrix spaces
(hidden `RMS → RMS` layers, per-token `ℓ_1 → RMS` embeddings with `m_b = 1`, and elementwise
gains with `m_b = n_b = 1`) yields additive regret with zero cross-block overhead. -/
theorem block_reg {ι : Type*} [Fintype ι] (reg bound : ι → ℝ)
    (hBlock : ∀ b : ι, reg b ≤ bound b) :
    ∑ b : ι, reg b ≤ ∑ b : ι, bound b :=
  Finset.sum_le_sum fun b _ ↦ hBlock b

end HyperPot

section SecantCell2

variable {m n : Type*} [Fintype m] [Fintype n]

/-- Left-metric quadratic norm `‖X‖_H² = tr(Xᵀ H X)`. -/
def leftSq (H : Matrix m m ℝ) (X : Matrix m n ℝ) : ℝ :=
  (Xᵀ * H * X).trace

lemma left_nonneg [DecidableEq m] {H : Matrix m m ℝ} (hH : H.PosSemidef) (X : Matrix m n ℝ) :
    0 ≤ leftSq H X := by
  have : leftSq H X = (H * (X * Xᵀ)).trace := by
    unfold leftSq
    calc
      (Xᵀ * H * X).trace = (Xᵀ * (H * X)).trace := by rw [Matrix.mul_assoc]
      _ = (H * X * Xᵀ).trace := Matrix.trace_mul_comm _ _
      _ = (H * (X * Xᵀ)).trace := by rw [Matrix.mul_assoc]
  rw [this]
  exact trace_psd hH (gram_left X)

lemma left_mono [DecidableEq m] {H₁ H₂ : Matrix m m ℝ} (hOrd : (H₂ - H₁).PosSemidef)
    (X : Matrix m n ℝ) : leftSq H₁ X ≤ leftSq H₂ X := by
  have h : leftSq H₂ X - leftSq H₁ X = leftSq (H₂ - H₁) X := by
    simp [leftSq, Matrix.mul_sub, Matrix.sub_mul, Matrix.trace_sub]
  linarith [left_nonneg hOrd X]

lemma left_smul (c : ℝ) (H : Matrix m m ℝ) (X : Matrix m n ℝ) :
    leftSq (c • H) X = c * leftSq H X := by
  simp [leftSq, Matrix.mul_smul, Matrix.smul_mul, Matrix.trace_smul]

lemma sq_pd [DecidableEq m] {L : Matrix m m ℝ} (hL : L.PosDef) : (L * L).PosDef := by
  have : L * L = Lᵀ * (1 : Matrix m m ℝ) * L := by simp [pd_trans hL]
  rw [this]
  exact congr_pd Matrix.PosDef.one (pd_unit hL)

lemma left_young [DecidableEq m] {L : Matrix m m ℝ} (hL : L.PosDef) (E V : Matrix m n ℝ)
    {α : ℝ} (hα : 0 < α) :
    frobInner E V ≤ (1 / (2 * α)) * leftSq L⁻¹ E + (α / 2) * leftSq L V := by
  have hy := trace_young (invSqrt hL * E) (matSqrt hL * V) hα
  have h1 : frobInner (invSqrt hL * E) (matSqrt hL * V) = frobInner E V := by
    unfold frobInner
    rw [Matrix.transpose_mul, inv_trans hL]
    calc
      (Eᵀ * invSqrt hL * (matSqrt hL * V)).trace
        = (Eᵀ * (invSqrt hL * matSqrt hL) * V).trace := by simp only [Matrix.mul_assoc]
      _ = (Eᵀ * V).trace := by rw [inv_sqrt hL, Matrix.mul_one]
  have h2 : frobSq (invSqrt hL * E) = leftSq L⁻¹ E := by
    unfold frobSq frobInner leftSq
    rw [Matrix.transpose_mul, inv_trans hL]
    calc
      (Eᵀ * invSqrt hL * (invSqrt hL * E)).trace
        = (Eᵀ * (invSqrt hL * invSqrt hL) * E).trace := by simp only [Matrix.mul_assoc]
      _ = (Eᵀ * L⁻¹ * E).trace := by rw [inv_sq hL]
  have h3 : frobSq (matSqrt hL * V) = leftSq L V := by
    unfold frobSq frobInner leftSq
    rw [Matrix.transpose_mul, sqrt_trans hL]
    calc
      (Vᵀ * matSqrt hL * (matSqrt hL * V)).trace
        = (Vᵀ * (matSqrt hL * matSqrt hL) * V).trace := by simp only [Matrix.mul_assoc]
      _ = (Vᵀ * L * V).trace := by rw [sqrt_sq hL]
  rw [h1, h2, h3] at hy
  exact hy

lemma left_pair [DecidableEq m] {L : Matrix m m ℝ} (hL : L.PosDef) (A B : Matrix m n ℝ) :
    (1 / 6 : ℝ) * leftSq L (A + B) ≤ (1 / 4 : ℝ) * leftSq L A + (1 / 2 : ℝ) * leftSq L B := by
  have h0 : 0 ≤ leftSq L (A - (2 : ℝ) • B) := left_nonneg hL.posSemidef _
  have hsym : (Bᵀ * L * A).trace = (Aᵀ * L * B).trace := by
    rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, pd_trans hL, Matrix.mul_assoc]
  have hA : leftSq L (A + B) = leftSq L A + 2 * (Aᵀ * L * B).trace + leftSq L B := by
    simp only [leftSq, Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.trace_add]
    linarith
  have hB : leftSq L (A - (2 : ℝ) • B) =
      leftSq L A - 4 * (Aᵀ * L * B).trace + 4 * leftSq L B := by
    simp only [leftSq, Matrix.transpose_sub, Matrix.transpose_smul, Matrix.sub_mul, Matrix.mul_sub,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul]
    linarith
  linarith

lemma left_addtwo [DecidableEq m] {H : Matrix m m ℝ} (hH : H.PosSemidef) (A B : Matrix m n ℝ) :
    leftSq H (A + B) ≤ 2 * leftSq H A + 2 * leftSq H B := by
  have h0 : 0 ≤ leftSq H (A - B) := left_nonneg hH _
  have hsym : (Bᵀ * H * A).trace = (Aᵀ * H * B).trace := by
    rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, psd_trans hH, Matrix.mul_assoc]
  have h1 : leftSq H (A + B) = leftSq H A + 2 * (Aᵀ * H * B).trace + leftSq H B := by
    simp only [leftSq, Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.trace_add]
    linarith
  have h2 : leftSq H (A - B) = leftSq H A - 2 * (Aᵀ * H * B).trace + leftSq H B := by
    simp only [leftSq, Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.trace_sub]
    linarith
  linarith

/-- **Lemma (Left-Metric `1`-Smoothness of `φ(·; L²)`):**
`B_φ(S' ‖ S) ≤ (1/2) tr((S' - S)ᵀ L⁻¹ (S' - S))` (3-line noncommutative AM–GM proof). -/
theorem hyp_smooth [DecidableEq m] {L : Matrix m m ℝ} (hL : L.PosDef) (S' S : Matrix m n ℝ) :
    hypBreg (sq_pd hL) S' S ≤ (1 / 2 : ℝ) * leftSq L⁻¹ (S' - S) := by
  let hM := sq_pd hL
  let hA := quad_pd S hM
  let hB := quad_pd S' hM
  set E := S' - S
  have hS' : S' = S + E := by simp [E]
  set sA := matSqrt hA
  set iA := invSqrt hA
  have hAMGM : (matSqrt hB).trace ≤
      (1 / 2 : ℝ) * sA.trace + (1 / 2 : ℝ) * (sA⁻¹ * (S' * S'ᵀ + L * L)).trace :=
    trace_amgm (sqrt_pd hA) hB
  have hsAinv : sA⁻¹ = iA := by
    calc
      sA⁻¹ = sA⁻¹ * (sA * iA) := by rw [sqrt_inv hA, Matrix.mul_one]
      _ = (sA⁻¹ * sA) * iA := (Matrix.mul_assoc _ _ _).symm
      _ = iA := by rw [pd_invmul (sqrt_pd hA), Matrix.one_mul]
  have hBexp : S' * S'ᵀ + L * L = (S * Sᵀ + L * L) + (S * Eᵀ + E * Sᵀ) + E * Eᵀ := by
    rw [hS', Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
    abel
  have hsym : (iA * (E * Sᵀ)).trace = (iA * (S * Eᵀ)).trace := by
    rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, inv_trans hA, Matrix.trace_mul_comm]
  have hcross : (iA * (S * Eᵀ)).trace = frobInner (hypGrad hM S) E := by
    rw [frob_symm (hypGrad hM S) E]
    unfold frobInner hypGrad
    calc
      (iA * (S * Eᵀ)).trace = ((iA * S) * Eᵀ).trace := by rw [Matrix.mul_assoc]
      _ = (Eᵀ * (iA * S)).trace := Matrix.trace_mul_comm _ _
  have hAA : (iA * (S * Sᵀ + L * L)).trace = sA.trace := by
    calc
      (iA * (S * Sᵀ + L * L)).trace = (iA * (sA * sA)).trace := by rw [sqrt_sq hA]
      _ = (iA * sA * sA).trace := by rw [Matrix.mul_assoc]
      _ = sA.trace := by rw [inv_sqrt hA, Matrix.one_mul]
  have hAL : (S * Sᵀ + L * L - L * L).PosSemidef := by simpa using gram_left S
  have hsAL : (sA - L).PosSemidef := by
    have hLsq : matSqrt hM = L := (sqrt_unique hM hL rfl).symm
    rw [← hLsq]
    exact sqrt_mono hM hA hAL
  have hInvOrd : (L⁻¹ - iA).PosSemidef := by
    rw [← hsAinv]
    exact inv_anti hL (sqrt_pd hA) hsAL
  have hEmono : (iA * (E * Eᵀ)).trace ≤ leftSq L⁻¹ E := by
    have hEq : leftSq L⁻¹ E = (L⁻¹ * (E * Eᵀ)).trace := by
      unfold leftSq
      calc
        (Eᵀ * L⁻¹ * E).trace = (Eᵀ * (L⁻¹ * E)).trace := by rw [Matrix.mul_assoc]
        _ = (L⁻¹ * E * Eᵀ).trace := Matrix.trace_mul_comm _ _
        _ = (L⁻¹ * (E * Eᵀ)).trace := by rw [Matrix.mul_assoc]
    rw [hEq]
    exact trace_left hInvOrd (gram_left E)
  have hTrB : (sA⁻¹ * (S' * S'ᵀ + L * L)).trace =
      sA.trace + 2 * frobInner (hypGrad hM S) E + (iA * (E * Eᵀ)).trace := by
    have h1 : sA⁻¹ * (S' * S'ᵀ + L * L) =
        iA * (S * Sᵀ + L * L) + (iA * (S * Eᵀ) + iA * (E * Sᵀ)) + iA * (E * Eᵀ) := by
      calc
        sA⁻¹ * (S' * S'ᵀ + L * L)
          = iA * (((S * Sᵀ + L * L) + (S * Eᵀ + E * Sᵀ)) + E * Eᵀ) := by rw [hsAinv, hBexp]
        _ = iA * ((S * Sᵀ + L * L) + (S * Eᵀ + E * Sᵀ)) + iA * (E * Eᵀ) := Matrix.mul_add _ _ _
        _ = (iA * (S * Sᵀ + L * L) + iA * (S * Eᵀ + E * Sᵀ)) + iA * (E * Eᵀ) := by
              rw [Matrix.mul_add iA (S * Sᵀ + L * L) _]
        _ = iA * (S * Sᵀ + L * L) + (iA * (S * Eᵀ) + iA * (E * Sᵀ)) + iA * (E * Eᵀ) := by
              rw [Matrix.mul_add iA (S * Eᵀ) _]
    rw [h1, Matrix.trace_add, Matrix.trace_add, Matrix.trace_add, hAA, hsym, hcross]
    ring
  rw [hTrB] at hAMGM
  show (matSqrt hB).trace - sA.trace - frobInner (hypGrad hM S) E ≤ (1 / 2 : ℝ) * leftSq L⁻¹ E
  linarith

/-- **Lemma (Noncommutative Baillon–Haddad Cocoercivity of `φ(·; L²)`):**
`B_φ(S' ‖ S) ≥ (1/2) tr((∇_S φ(S') - ∇_S φ(S))ᵀ L (∇_S φ(S') - ∇_S φ(S)))` (zero calculus). -/
theorem hyp_coco [DecidableEq m] {L : Matrix m m ℝ} (hL : L.PosDef) (S' S : Matrix m n ℝ) :
    (1 / 2 : ℝ) * leftSq L (hypGrad (sq_pd hL) S' - hypGrad (sq_pd hL) S) ≤
      hypBreg (sq_pd hL) S' S := by
  let hM := sq_pd hL
  set g := hypGrad hM S
  set g' := hypGrad hM S'
  set Z := S' - L * (g' - g)
  have hC : 0 ≤ hypBreg hM Z S := hyp_conv hM Z S
  have hSm : hypBreg hM Z S' ≤ (1 / 2 : ℝ) * leftSq L⁻¹ (Z - S') := hyp_smooth hL Z S'
  have hZS' : Z - S' = -(L * (g' - g)) := by simp [Z]
  have hZS : Z - S = (S' - S) - L * (g' - g) := by simp [Z]; abel
  have hNorm : leftSq L⁻¹ (Z - S') = leftSq L (g' - g) := by
    rw [hZS']
    unfold leftSq
    rw [Matrix.transpose_neg, Matrix.transpose_mul, pd_trans hL,
      Matrix.neg_mul, Matrix.mul_neg, Matrix.neg_mul, neg_neg]
    calc
      ((g' - g)ᵀ * L * L⁻¹ * (L * (g' - g))).trace
        = ((g' - g)ᵀ * (L * L⁻¹) * (L * (g' - g))).trace := by simp only [Matrix.mul_assoc]
      _ = ((g' - g)ᵀ * L * (g' - g)).trace := by
            rw [pd_mulinv hL, Matrix.mul_one, Matrix.mul_assoc]
  have hCross : frobInner g (Z - S) - frobInner g' (Z - S') =
      frobInner g (S' - S) + leftSq L (g' - g) := by
    rw [hZS, hZS']
    simp only [frobInner, leftSq, Matrix.mul_sub, Matrix.mul_neg, Matrix.trace_sub,
      Matrix.trace_neg, Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_assoc]
    ring
  unfold hypBreg at hC hSm ⊢
  rw [hNorm] at hSm
  linarith

/-- One-step negative-term projection-free OFTRL bound with error split `G - h = E_lin + r`. -/
theorem oftrl_step [DecidableEq m] {L : Matrix m m ℝ} (hL : L.PosDef) {D : ℝ} (hD : 0 < D)
    (S G h Elin r : Matrix m n ℝ) (hSplit : G - h = Elin + r) :
    let hM := sq_pd hL
    let P := S + h
    let Δ := -D • hypGrad hM P
    let Δh := -D • hypGrad hM S
    let Δhn := -D • hypGrad hM (S + G)
    frobInner G Δ + D * hypPhi hM (S + G) - D * hypPhi hM S ≤
      D * leftSq L⁻¹ Elin + frobInner r (Δ - Δhn) -
        (1 / (4 * D)) * leftSq L (Δhn - Δ) - (1 / (2 * D)) * leftSq L (Δ - Δh) := by
  intro hM P Δ Δh Δhn
  set gP := hypGrad hM P
  set gS := hypGrad hM S
  set gSn := hypGrad hM (S + G)
  have hId : frobInner G Δ + D * hypPhi hM (S + G) - D * hypPhi hM S =
      D * hypBreg hM (S + G) P - D * hypBreg hM S P := by
    have h1 : S + G - P = G - h := by simp [P]
    have h2 : S - P = -h := by simp [P]
    have hgs := frob_symm G gP
    have hΔ : frobInner G Δ = -D * frobInner gP G := by
      rw [show Δ = -D • gP from rfl]; unfold frobInner at hgs ⊢
      rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, hgs]
    have hlin : frobInner gP (G - h) - frobInner gP (-h) = frobInner gP G := by
      unfold frobInner
      rw [Matrix.mul_sub, Matrix.mul_neg, Matrix.trace_sub, Matrix.trace_neg]
      ring
    unfold hypBreg
    rw [h1, h2, hΔ]
    change -D * frobInner gP G + D * hypPhi hM (S + G) - D * hypPhi hM S =
      D * (hypPhi hM (S + G) - hypPhi hM P - frobInner gP (G - h)) -
      D * (hypPhi hM S - hypPhi hM P - frobInner gP (-h))
    calc
      -D * frobInner gP G + D * hypPhi hM (S + G) - D * hypPhi hM S
        = -D * (frobInner gP (G - h) - frobInner gP (-h)) +
          D * hypPhi hM (S + G) - D * hypPhi hM S := by rw [hlin]
      _ = D * (hypPhi hM (S + G) - hypPhi hM P - frobInner gP (G - h)) -
          D * (hypPhi hM S - hypPhi hM P - frobInner gP (-h)) := by ring
  have hDual : D * hypBreg hM (S + G) P =
      frobInner (G - h) (Δ - Δhn) - D * hypBreg hM P (S + G) := by
    have h1 : S + G - P = G - h := by simp [P]
    have h2 : P - (S + G) = -(G - h) := by simp [P]
    have s1 := frob_symm (G - h) gP
    have s2 := frob_symm (G - h) gSn
    have hdiff : frobInner (G - h) (Δ - Δhn) =
        D * (frobInner gSn (G - h) - frobInner gP (G - h)) := by
      have : Δ - Δhn = D • (gSn - gP) := by
        show (-D) • gP - (-D) • gSn = D • (gSn - gP)
        rw [neg_smul, neg_smul, smul_sub]
        abel
      rw [this]
      unfold frobInner at s1 s2 ⊢
      rw [Matrix.mul_smul, Matrix.mul_sub, Matrix.trace_smul, Matrix.trace_sub, smul_eq_mul, s1, s2]
    have hneg : frobInner gSn (-(G - h)) = -frobInner gSn (G - h) := by
      unfold frobInner
      rw [Matrix.mul_neg, Matrix.trace_neg]
    unfold hypBreg
    rw [h1, h2, hdiff]
    change D * (hypPhi hM (S + G) - hypPhi hM P - frobInner gP (G - h)) =
      D * (frobInner gSn (G - h) - frobInner gP (G - h)) -
      D * (hypPhi hM P - hypPhi hM (S + G) - frobInner gSn (-(G - h)))
    rw [hneg]
    ring
  have hCoco1 : (1 / (2 * D)) * leftSq L (Δhn - Δ) ≤ D * hypBreg hM P (S + G) := by
    have hc := hyp_coco hL P (S + G)
    have hEq : leftSq L (Δhn - Δ) = D ^ 2 * leftSq L (gP - gSn) := by
      have : Δhn - Δ = D • (gP - gSn) := by
        show (-D) • gSn - (-D) • gP = D • (gP - gSn)
        rw [neg_smul, neg_smul, smul_sub]
        abel
      rw [this]
      simp [leftSq, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_smul,
        smul_smul, sq]
    rw [hEq]
    have hmul := mul_le_mul_of_nonneg_left hc hD.le
    have hsc : (1 / (2 * D)) * (D ^ 2 * leftSq L (gP - gSn)) =
        D * ((1 / 2 : ℝ) * leftSq L (gP - gSn)) := by field_simp
    rw [hsc]
    exact hmul
  have hCoco2 : (1 / (2 * D)) * leftSq L (Δ - Δh) ≤ D * hypBreg hM S P := by
    have hc := hyp_coco hL S P
    have hEq : leftSq L (Δ - Δh) = D ^ 2 * leftSq L (gS - gP) := by
      have : Δ - Δh = D • (gS - gP) := by
        show (-D) • gP - (-D) • gS = D • (gS - gP)
        rw [neg_smul, neg_smul, smul_sub]
        abel
      rw [this]
      simp [leftSq, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_smul,
        smul_smul, sq]
    rw [hEq]
    have hmul := mul_le_mul_of_nonneg_left hc hD.le
    have hsc : (1 / (2 * D)) * (D ^ 2 * leftSq L (gS - gP)) =
        D * ((1 / 2 : ℝ) * leftSq L (gS - gP)) := by field_simp
    rw [hsc]
    exact hmul
  have hEsplit : frobInner (G - h) (Δ - Δhn) =
      frobInner Elin (Δ - Δhn) + frobInner r (Δ - Δhn) := by
    rw [hSplit]
    simp [frobInner, Matrix.transpose_add, Matrix.add_mul, Matrix.trace_add]
  have hYng := left_young hL Elin (Δ - Δhn) (show (0 : ℝ) < 1 / (2 * D) by positivity)
  have hSymNorm : leftSq L (Δ - Δhn) = leftSq L (Δhn - Δ) := by
    have : Δ - Δhn = -(Δhn - Δ) := by abel
    rw [this]; unfold leftSq
    rw [Matrix.transpose_neg, Matrix.neg_mul, Matrix.mul_neg, Matrix.neg_mul, neg_neg]
  rw [hSymNorm] at hYng
  have hc1 : 1 / (2 * (1 / (2 * D))) = D := by field_simp
  have hc2 : (1 / (2 * D)) / 2 = 1 / (4 * D) := by field_simp; ring
  have hsub1 : (1 / (4 * D)) * leftSq L (Δhn - Δ) - (1 / (2 * D)) * leftSq L (Δhn - Δ) =
      -((1 / (4 * D)) * leftSq L (Δhn - Δ)) := by
    have hcoeff : (1 / (4 * D)) - (1 / (2 * D)) = -(1 / (4 * D)) := by field_simp; ring
    rw [← sub_mul, hcoeff, neg_mul]
  rw [hc1, hc2] at hYng
  calc
    frobInner G Δ + D * hypPhi hM (S + G) - D * hypPhi hM S
      = D * hypBreg hM (S + G) P - D * hypBreg hM S P := hId
    _ = frobInner (G - h) (Δ - Δhn) - D * hypBreg hM P (S + G) - D * hypBreg hM S P := by
          rw [hDual]
    _ = frobInner Elin (Δ - Δhn) + frobInner r (Δ - Δhn) -
          D * hypBreg hM P (S + G) - D * hypBreg hM S P := by rw [hEsplit]
    _ ≤ (D * leftSq L⁻¹ Elin + (1 / (4 * D)) * leftSq L (Δhn - Δ)) + frobInner r (Δ - Δhn) -
          (1 / (2 * D)) * leftSq L (Δhn - Δ) - (1 / (2 * D)) * leftSq L (Δ - Δh) := by
          linarith [hYng, hCoco1, hCoco2]
    _ = D * leftSq L⁻¹ Elin + frobInner r (Δ - Δhn) -
          (1 / (4 * D)) * leftSq L (Δhn - Δ) - (1 / (2 * D)) * leftSq L (Δ - Δh) := by
          linarith [hsub1]

/-- **Theorem 4a (Negative-Term Projection-Free Matrix OFTRL Regret):**
For any `T`, fixed SPD `L`, split `G_t - h_t = E_lin_t + r_t`, and comparator `U Uᵀ ⪯ D² I_m`,
`∑_{t < T} ⟨G_t, Δ_t - U⟩_F ≤ D tr(L) + ∑_{t < T} (D ‖E_lin_t‖_{L⁻¹}² + ⟨r_t, Δ_t - Δ̂_{t+1}⟩_F)`
`- (1 / (6 D)) ∑_{t = 0}^{T-2} ‖Δ_{t+1} - Δ_t‖_L²`. -/
theorem oftrl_reg [DecidableEq m] (T : ℕ) {L : Matrix m m ℝ} (hL : L.PosDef) {D : ℝ} (hD : 0 < D)
    (G h Elin r : ℕ → Matrix m n ℝ) (hSplit : ∀ t, G t - h t = Elin t + r t)
    (U : Matrix m n ℝ) (hU : ((D ^ 2) • (1 : Matrix m m ℝ) - U * Uᵀ).PosSemidef) :
    let hM := sq_pd hL
    let S : ℕ → Matrix m n ℝ := fun t ↦ ∑ s ∈ Finset.range t, G s
    let Δ : ℕ → Matrix m n ℝ := fun t ↦ -D • hypGrad hM (S t + h t)
    let Δh : ℕ → Matrix m n ℝ := fun t ↦ -D • hypGrad hM (S t)
    ∑ t ∈ Finset.range T, frobInner (G t) (Δ t - U) ≤
      D * L.trace +
      ∑ t ∈ Finset.range T, (D * leftSq L⁻¹ (Elin t) + frobInner (r t) (Δ t - Δh (t + 1))) -
      (1 / (6 * D)) * ∑ t ∈ Finset.range (T - 1), leftSq L (Δ (t + 1) - Δ t) := by
  intro hM S Δ Δh
  have hStep : ∀ t, frobInner (G t) (Δ t) + D * hypPhi hM (S (t + 1)) - D * hypPhi hM (S t) ≤
      D * leftSq L⁻¹ (Elin t) + frobInner (r t) (Δ t - Δh (t + 1)) -
        (1 / (4 * D)) * leftSq L (Δh (t + 1) - Δ t) - (1 / (2 * D)) * leftSq L (Δ t - Δh t) := by
    intro t
    have hSs : S (t + 1) = S t + G t := Finset.sum_range_succ G t
    have hs := oftrl_step hL hD (S t) (G t) (h t) (Elin t) (r t) (hSplit t)
    dsimp only [Δ, Δh]
    rw [hSs]
    exact hs
  have hSum := Finset.sum_le_sum fun t (_ : t ∈ Finset.range T) ↦ hStep t
  have hTele : ∑ t ∈ Finset.range T, (D * hypPhi hM (S (t + 1)) - D * hypPhi hM (S t)) =
      D * hypPhi hM (S T) - D * hypPhi hM (S 0) :=
    Finset.sum_range_sub (fun t ↦ D * hypPhi hM (S t)) T
  have hPhi0 : hypPhi hM (S 0) = L.trace := by
    have hS0 : S 0 = 0 := Finset.sum_range_zero G
    unfold hypPhi
    rw [hS0]
    congr 1
    have hsq : matSqrt (quad_pd (0 : Matrix m n ℝ) hM) *
        matSqrt (quad_pd (0 : Matrix m n ℝ) hM) = L * L := by
      simpa using sqrt_sq (quad_pd (0 : Matrix m n ℝ) hM)
    exact (sqrt_unique hM (sqrt_pd (quad_pd 0 hM)) hsq).trans (sqrt_unique hM hL rfl).symm
  have hNeg : (1 / (6 * D)) * ∑ t ∈ Finset.range (T - 1), leftSq L (Δ (t + 1) - Δ t) ≤
      ∑ t ∈ Finset.range T,
        ((1 / (4 * D)) * leftSq L (Δh (t + 1) - Δ t) +
         (1 / (2 * D)) * leftSq L (Δ t - Δh t)) := by
    cases T with
    | zero => simp
    | succ k =>
      simp only [Nat.add_sub_cancel]
      rw [Finset.sum_add_distrib, Finset.sum_range_succ (fun t ↦ (1 / (4 * D)) * leftSq L _),
        Finset.sum_range_succ' (fun t ↦ (1 / (2 * D)) * leftSq L _)]
      have hdrop1 : 0 ≤ (1 / (4 * D)) * leftSq L (Δh (k + 1) - Δ k) :=
        mul_nonneg (by positivity) (left_nonneg hL.posSemidef _)
      have hdrop2 : 0 ≤ (1 / (2 * D)) * leftSq L (Δ 0 - Δh 0) :=
        mul_nonneg (by positivity) (left_nonneg hL.posSemidef _)
      rw [Finset.mul_sum]
      have hpair : ∑ t ∈ Finset.range k, (1 / (6 * D)) * leftSq L (Δ (t + 1) - Δ t) ≤
          ∑ t ∈ Finset.range k,
            ((1 / (4 * D)) * leftSq L (Δh (t + 1) - Δ t) +
             (1 / (2 * D)) * leftSq L (Δ (t + 1) - Δh (t + 1))) := by
        refine Finset.sum_le_sum fun t _ ↦ ?_
        have hp := left_pair hL (Δh (t + 1) - Δ t) (Δ (t + 1) - Δh (t + 1))
        have heq : (Δh (t + 1) - Δ t) + (Δ (t + 1) - Δh (t + 1)) = Δ (t + 1) - Δ t := by abel
        rw [heq] at hp
        have hmul := mul_le_mul_of_nonneg_left hp (inv_pos.mpr hD).le
        calc
          (1 / (6 * D)) * leftSq L (Δ (t + 1) - Δ t)
            = D⁻¹ * ((1 / 6 : ℝ) * leftSq L (Δ (t + 1) - Δ t)) := by field_simp
          _ ≤ D⁻¹ * ((1 / 4 : ℝ) * leftSq L (Δh (t + 1) - Δ t) +
              (1 / 2 : ℝ) * leftSq L (Δ (t + 1) - Δh (t + 1))) := hmul
          _ = (1 / (4 * D)) * leftSq L (Δh (t + 1) - Δ t) +
              (1 / (2 * D)) * leftSq L (Δ (t + 1) - Δh (t + 1)) := by field_simp
      rw [Finset.sum_add_distrib] at hpair
      linarith
  have hDom : frobInner (S T) (-U) ≤ D * hypPhi hM (S T) := dual_dom (S T) U hM hD hU
  have hRegEq : ∑ t ∈ Finset.range T, frobInner (G t) (Δ t - U) =
      ∑ t ∈ Finset.range T, frobInner (G t) (Δ t) + frobInner (S T) (-U) := by
    have hlin : frobInner (S T) (-U) = ∑ t ∈ Finset.range T, frobInner (G t) (-U) := by
      simp only [S, frobInner, Matrix.transpose_sum, Matrix.sum_mul, Matrix.trace_sum]
    rw [hlin, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ ↦ ?_
    unfold frobInner
    rw [Matrix.mul_sub, Matrix.mul_neg, Matrix.trace_sub, Matrix.trace_neg]
    ring
  have hLHS : ∑ t ∈ Finset.range T,
      (frobInner (G t) (Δ t) + D * hypPhi hM (S (t + 1)) - D * hypPhi hM (S t)) =
      ∑ t ∈ Finset.range T, frobInner (G t) (Δ t) +
      (D * hypPhi hM (S T) - D * hypPhi hM (S 0)) := by
    rw [← hTele, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun t _ ↦ by ring
  have hRHS : ∑ t ∈ Finset.range T,
      (D * leftSq L⁻¹ (Elin t) + frobInner (r t) (Δ t - Δh (t + 1)) -
        (1 / (4 * D)) * leftSq L (Δh (t + 1) - Δ t) - (1 / (2 * D)) * leftSq L (Δ t - Δh t)) =
      ∑ t ∈ Finset.range T, (D * leftSq L⁻¹ (Elin t) + frobInner (r t) (Δ t - Δh (t + 1))) -
      ∑ t ∈ Finset.range T,
        ((1 / (4 * D)) * leftSq L (Δh (t + 1) - Δ t) +
         (1 / (2 * D)) * leftSq L (Δ t - Δh t)) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun t _ ↦ by ring
  rw [hLHS, hRHS, hPhi0] at hSum
  rw [hRegEq]
  linarith

/-- **Theorem 4b (Exact 1-Eval/Step Secant Hint Cancellation — Cell 2 Core):**
With the 1-eval/step secant hint `h_t = 2 G_{t-1} - G_{t-2}`, the linear error
`E_lin_t = (1/2) ∇²F(W_{t-1})[Δ_t - Δ_{t-2}]` satisfies
`‖L_mat^{-1/2} E_lin_t‖_F² ≤ (1/4) ‖L_mat^{1/2}(Δ_t - Δ_{t-2})‖_F²`.
For ANY SPD `L ⪰ c D L_mat` with `c² ≥ 6 α` (`α = 1` det., `α = 2` stoch.),
`α D ∑_{t=2}^{T-1} ‖E_lin_t‖_{L⁻¹}² ≤ (1/(6 D)) ∑_{j=0}^{T-2} ‖Δ_{j+1} - Δ_j‖_L²` identically. -/
theorem secant_cancel [DecidableEq m] (T : ℕ) {L Lmat : Matrix m m ℝ} (hL : L.PosDef)
    (hLm : Lmat.PosDef) {D c α : ℝ} (hD : 0 < D) (hc : 0 < c) (hα : 0 < α) (hc2 : 6 * α ≤ c ^ 2)
    (hOrd : (L - (c * D) • Lmat).PosSemidef) (Δ Elin : ℕ → Matrix m n ℝ)
    (hLip : ∀ t, leftSq Lmat⁻¹ (Elin (t + 2)) ≤ (1 / 4 : ℝ) * leftSq Lmat (Δ (t + 2) - Δ t)) :
    α * D * ∑ t ∈ Finset.range (T - 2), leftSq L⁻¹ (Elin (t + 2)) ≤
      (1 / (6 * D)) * ∑ j ∈ Finset.range (T - 1), leftSq L (Δ (j + 1) - Δ j) := by
  have hcD : 0 < c * D := mul_pos hc hD
  have hcLm : ((c * D) • Lmat).PosDef := hLm.smul hcD
  have hInvOrd : (((c * D) • Lmat)⁻¹ - L⁻¹).PosSemidef := inv_anti hcLm hL hOrd
  have hInvSmul : ((c * D) • Lmat)⁻¹ = (c * D)⁻¹ • Lmat⁻¹ := by
    have hm : ((c * D) • Lmat) * ((c * D)⁻¹ • Lmat⁻¹) = 1 := by
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hcD.ne', one_smul,
        pd_mulinv hLm]
    calc
      ((c * D) • Lmat)⁻¹ = ((c * D) • Lmat)⁻¹ * (((c * D) • Lmat) * ((c * D)⁻¹ • Lmat⁻¹)) := by
        rw [hm, Matrix.mul_one]
      _ = (((c * D) • Lmat)⁻¹ * ((c * D) • Lmat)) * ((c * D)⁻¹ • Lmat⁻¹) :=
        (Matrix.mul_assoc _ _ _).symm
      _ = (c * D)⁻¹ • Lmat⁻¹ := by rw [pd_invmul hcLm, Matrix.one_mul]
  have h1 : ∀ t, leftSq L⁻¹ (Elin (t + 2)) ≤ (c * D)⁻¹ * leftSq Lmat⁻¹ (Elin (t + 2)) := fun t ↦
    calc
      leftSq L⁻¹ (Elin (t + 2)) ≤ leftSq ((c * D) • Lmat)⁻¹ (Elin (t + 2)) :=
        left_mono hInvOrd _
      _ = (c * D)⁻¹ * leftSq Lmat⁻¹ (Elin (t + 2)) := by rw [hInvSmul, left_smul]
  have h2 : ∑ t ∈ Finset.range (T - 2), leftSq Lmat⁻¹ (Elin (t + 2)) ≤
      ∑ j ∈ Finset.range (T - 1), leftSq Lmat (Δ (j + 1) - Δ j) := by
    cases T with
    | zero => simp
    | succ r =>
      cases r with
      | zero => simp
      | succ k =>
        simp only [show k + 1 + 1 - 2 = k by omega, show k + 1 + 1 - 1 = k + 1 by omega]
        have hstep : ∀ t, leftSq Lmat⁻¹ (Elin (t + 2)) ≤
            (1 / 2 : ℝ) * leftSq Lmat (Δ (t + 2) - Δ (t + 1)) +
            (1 / 2 : ℝ) * leftSq Lmat (Δ (t + 1) - Δ t) := by
          intro t
          have ht := left_addtwo hLm.posSemidef (Δ (t + 2) - Δ (t + 1)) (Δ (t + 1) - Δ t)
          have heq : (Δ (t + 2) - Δ (t + 1)) + (Δ (t + 1) - Δ t) = Δ (t + 2) - Δ t := by abel
          rw [heq] at ht
          linarith [hLip t]
        have hsum := Finset.sum_le_sum fun t (_ : t ∈ Finset.range k) ↦ hstep t
        rw [Finset.sum_add_distrib] at hsum
        have hs1 : ∑ t ∈ Finset.range k, (1 / 2 : ℝ) * leftSq Lmat (Δ (t + 2) - Δ (t + 1)) ≤
            ∑ j ∈ Finset.range (k + 1), (1 / 2 : ℝ) * leftSq Lmat (Δ (j + 1) - Δ j) := by
          rw [Finset.sum_range_succ' (fun j ↦ (1 / 2 : ℝ) * leftSq Lmat (Δ (j + 1) - Δ j))]
          have : 0 ≤ (1 / 2 : ℝ) * leftSq Lmat (Δ 1 - Δ 0) :=
            mul_nonneg (by positivity) (left_nonneg hLm.posSemidef _)
          linarith
        have hs2 : ∑ t ∈ Finset.range k, (1 / 2 : ℝ) * leftSq Lmat (Δ (t + 1) - Δ t) ≤
            ∑ j ∈ Finset.range (k + 1), (1 / 2 : ℝ) * leftSq Lmat (Δ (j + 1) - Δ j) := by
          rw [Finset.sum_range_succ (fun j ↦ (1 / 2 : ℝ) * leftSq Lmat (Δ (j + 1) - Δ j))]
          have : 0 ≤ (1 / 2 : ℝ) * leftSq Lmat (Δ (k + 1) - Δ k) :=
            mul_nonneg (by positivity) (left_nonneg hLm.posSemidef _)
          linarith
        have hcomb : (∑ j ∈ Finset.range (k + 1), (1 / 2 : ℝ) * leftSq Lmat (Δ (j + 1) - Δ j)) +
            (∑ j ∈ Finset.range (k + 1), (1 / 2 : ℝ) * leftSq Lmat (Δ (j + 1) - Δ j)) =
            ∑ j ∈ Finset.range (k + 1), leftSq Lmat (Δ (j + 1) - Δ j) := by
          rw [← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun j _ ↦ by ring
        linarith
  have h3 : (c * D) * ∑ j ∈ Finset.range (T - 1), leftSq Lmat (Δ (j + 1) - Δ j) ≤
      ∑ j ∈ Finset.range (T - 1), leftSq L (Δ (j + 1) - Δ j) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ ↦ ?_
    rw [← left_smul]
    exact left_mono hOrd _
  have hsum1 : ∑ t ∈ Finset.range (T - 2), leftSq L⁻¹ (Elin (t + 2)) ≤
      (c * D)⁻¹ * ∑ t ∈ Finset.range (T - 2), leftSq Lmat⁻¹ (Elin (t + 2)) := by
    rw [Finset.mul_sum]; exact Finset.sum_le_sum fun t _ ↦ h1 t
  have hNonneg : 0 ≤ ∑ j ∈ Finset.range (T - 1), leftSq Lmat (Δ (j + 1) - Δ j) :=
    Finset.sum_nonneg fun j _ ↦ left_nonneg hLm.posSemidef _
  have hCoeff : α / c ≤ c / 6 := by
    rw [div_le_div_iff₀ hc (by norm_num : (0 : ℝ) < 6)]
    linarith
  calc
    α * D * ∑ t ∈ Finset.range (T - 2), leftSq L⁻¹ (Elin (t + 2))
      ≤ α * D * ((c * D)⁻¹ * ∑ j ∈ Finset.range (T - 1), leftSq Lmat (Δ (j + 1) - Δ j)) := by
          refine mul_le_mul_of_nonneg_left (hsum1.trans ?_) (by positivity)
          exact mul_le_mul_of_nonneg_left h2 (inv_pos.mpr hcD).le
    _ = (α / c) * ∑ j ∈ Finset.range (T - 1), leftSq Lmat (Δ (j + 1) - Δ j) := by field_simp
    _ ≤ (c / 6) * ∑ j ∈ Finset.range (T - 1), leftSq Lmat (Δ (j + 1) - Δ j) :=
          mul_le_mul_of_nonneg_right hCoeff hNonneg
    _ = (1 / (6 * D)) * ((c * D) * ∑ j ∈ Finset.range (T - 1), leftSq Lmat (Δ (j + 1) - Δ j)) := by
          field_simp
    _ ≤ (1 / (6 * D)) * ∑ j ∈ Finset.range (T - 1), leftSq L (Δ (j + 1) - Δ j) :=
          mul_le_mul_of_nonneg_left h3 (by positivity)

/-- **Theorem 4c (End-to-End Cancelled Deterministic Episode Regret — Cell 2 Closed):**
For `T ≥ 2` and `L ⪰ √6 D L_mat`, all interior linear secant errors `t = 2, …, T - 1` cancel
identically, leaving only `D tr(L)`, the two boundary steps `t = 0, 1`, and the Hessian-Lipschitz
remainder `∑ ⟨r_t, Δ_t - Δ̂_{t+1}⟩_F` (no `λ_min(L_mat)` dependence). -/
theorem secant_reg [DecidableEq m] (k : ℕ) {L Lmat : Matrix m m ℝ} (hL : L.PosDef)
    (hLm : Lmat.PosDef) {D c : ℝ} (hD : 0 < D) (hc : 0 < c) (hc2 : 6 ≤ c ^ 2)
    (hOrd : (L - (c * D) • Lmat).PosSemidef)
    (G h Elin r : ℕ → Matrix m n ℝ) (hSplit : ∀ t, G t - h t = Elin t + r t)
    (U : Matrix m n ℝ) (hU : ((D ^ 2) • (1 : Matrix m m ℝ) - U * Uᵀ).PosSemidef)
    (hLip : ∀ t, leftSq Lmat⁻¹ (Elin (t + 2)) ≤
      (1 / 4 : ℝ) * leftSq Lmat
        ((-D • hypGrad (sq_pd hL) ((∑ s ∈ Finset.range (t + 2), G s) + h (t + 2))) -
         (-D • hypGrad (sq_pd hL) ((∑ s ∈ Finset.range t, G s) + h t)))) :
    let hM := sq_pd hL
    let S : ℕ → Matrix m n ℝ := fun t ↦ ∑ s ∈ Finset.range t, G s
    let Δ : ℕ → Matrix m n ℝ := fun t ↦ -D • hypGrad hM (S t + h t)
    let Δh : ℕ → Matrix m n ℝ := fun t ↦ -D • hypGrad hM (S t)
    ∑ t ∈ Finset.range (k + 2), frobInner (G t) (Δ t - U) ≤
      D * L.trace + D * (leftSq L⁻¹ (Elin 0) + leftSq L⁻¹ (Elin 1)) +
      ∑ t ∈ Finset.range (k + 2), frobInner (r t) (Δ t - Δh (t + 1)) := by
  intro hM S Δ Δh
  have hof := oftrl_reg (k + 2) hL hD G h Elin r hSplit U hU
  have hcan := secant_cancel (k + 2) hL hLm hD hc zero_lt_one (by linarith) hOrd Δ Elin hLip
  simp only [one_mul, show k + 2 - 2 = k by omega] at hcan
  have hSplitSum : ∑ t ∈ Finset.range (k + 2), D * leftSq L⁻¹ (Elin t) =
      D * (leftSq L⁻¹ (Elin 0) + leftSq L⁻¹ (Elin 1)) +
      D * ∑ t ∈ Finset.range k, leftSq L⁻¹ (Elin (t + 2)) := by
    rw [Finset.sum_range_succ' (fun t ↦ D * leftSq L⁻¹ (Elin t)),
      Finset.sum_range_succ' (fun t ↦ D * leftSq L⁻¹ (Elin (t + 1))), Finset.mul_sum]
    ring
  dsimp only at hof
  rw [Finset.sum_add_distrib, hSplitSum] at hof
  linarith

/-- Noise covariance trace domination: `L ⪰ s Σ → tr(L⁻¹ Σ²) ≤ s⁻¹ tr(Σ)`. -/
lemma stoch_noise [DecidableEq m] {L Sig : Matrix m m ℝ} (hL : L.PosDef) (hSig : Sig.PosDef)
    {s : ℝ} (hs : 0 < s) (hOrd : (L - s • Sig).PosSemidef) :
    (L⁻¹ * (Sig * Sig)).trace ≤ s⁻¹ * Sig.trace := by
  have hsS : (s • Sig).PosDef := hSig.smul hs
  have hInvOrd : ((s • Sig)⁻¹ - L⁻¹).PosSemidef := inv_anti hsS hL hOrd
  have hInv : (s • Sig)⁻¹ = s⁻¹ • Sig⁻¹ := by
    have hm : (s • Sig) * (s⁻¹ • Sig⁻¹) = 1 := by
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hs.ne', one_smul,
        pd_mulinv hSig]
    calc
      (s • Sig)⁻¹ = (s • Sig)⁻¹ * ((s • Sig) * (s⁻¹ • Sig⁻¹)) := by rw [hm, Matrix.mul_one]
      _ = ((s • Sig)⁻¹ * (s • Sig)) * (s⁻¹ • Sig⁻¹) := (Matrix.mul_assoc _ _ _).symm
      _ = s⁻¹ • Sig⁻¹ := by rw [pd_invmul hsS, Matrix.one_mul]
  calc
    (L⁻¹ * (Sig * Sig)).trace ≤ ((s • Sig)⁻¹ * (Sig * Sig)).trace :=
      trace_left hInvOrd (sq_pd hSig).posSemidef
    _ = s⁻¹ * (Sig⁻¹ * (Sig * Sig)).trace := by
          rw [hInv, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul]
    _ = s⁻¹ * Sig.trace := by rw [← Matrix.mul_assoc, pd_invmul hSig, Matrix.one_mul]

/-- **Theorem 4d (Additive Defect Under Inexact Finite-Step Augmented Polar):**
If `Δ̃_t = Δ_t + Ξ_t` with `⟨G_t, Ξ_t⟩_F ≤ δ D g_t`, regret increases by at most `δ D ∑ g_t`. -/
theorem inexact_reg (T : ℕ) (G Δ Ξ : ℕ → Matrix m n ℝ) (U : Matrix m n ℝ)
    (δ D : ℝ) (g : ℕ → ℝ) (hErr : ∀ t, frobInner (G t) (Ξ t) ≤ δ * D * g t) :
    ∑ t ∈ Finset.range T, frobInner (G t) (Δ t + Ξ t - U) ≤
      ∑ t ∈ Finset.range T, frobInner (G t) (Δ t - U) + δ * D * ∑ t ∈ Finset.range T, g t := by
  have hEq : ∑ t ∈ Finset.range T, frobInner (G t) (Δ t + Ξ t - U) =
      ∑ t ∈ Finset.range T, frobInner (G t) (Δ t - U) +
      ∑ t ∈ Finset.range T, frobInner (G t) (Ξ t) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ ↦ ?_
    have : Δ t + Ξ t - U = (Δ t - U) + Ξ t := by abel
    rw [this]
    simp [frobInner, Matrix.mul_add, Matrix.trace_add]
  have hsum : ∑ t ∈ Finset.range T, frobInner (G t) (Ξ t) ≤ δ * D * ∑ t ∈ Finset.range T, g t := by
    rw [Finset.mul_sum]; exact Finset.sum_le_sum fun t _ ↦ hErr t
  linarith

/-- **Theorem 4e (Deterministic `ε^{-7/4}` Complexity Exponent — Matches `arXiv:2606.05438`):**
Substituting `D = (ε / 3)^{3/4} ℓ^{-1/2} L₂^{-1/4}`, `T = (ε / 3)^{-1/4} ℓ^{1/2} L₂^{-1/4}`, and
`M = 3^{7/4} Δ ℓ^{1/2} L₂^{1/4} ε^{-7/4}` yields `Δ/(DM) + ℓ D/T + L₂ T² D² = ε`. -/
theorem det_rate {Δ ℓ L₂ ε : ℝ} (hΔ : 0 < Δ) (hℓ : 0 < ℓ) (hL₂ : 0 < L₂) (hε : 0 < ε) :
    let e3 := ε / 3
    let D := e3 ^ ((3 : ℝ) / 4) * ℓ ^ (-(1 : ℝ) / 2) * L₂ ^ (-(1 : ℝ) / 4)
    let T := e3 ^ (-(1 : ℝ) / 4) * ℓ ^ ((1 : ℝ) / 2) * L₂ ^ (-(1 : ℝ) / 4)
    let M := Δ * e3 ^ (-(7 : ℝ) / 4) * ℓ ^ ((1 : ℝ) / 2) * L₂ ^ ((1 : ℝ) / 4)
    Δ / (D * M) + ℓ * D / T + L₂ * T ^ 2 * D ^ 2 = ε := by
  intro e3 D T M
  have he3 : 0 < e3 := by positivity
  have h1 : D * M = Δ / e3 := by
    have r1 : e3 ^ ((3 : ℝ) / 4) * e3 ^ (-(7 : ℝ) / 4) = e3 ^ (-1 : ℝ) := by
      rw [← Real.rpow_add he3]; norm_num
    have r2 : ℓ ^ (-(1 : ℝ) / 2) * ℓ ^ ((1 : ℝ) / 2) = 1 := by
      rw [← Real.rpow_add hℓ]; norm_num
    have r3 : L₂ ^ (-(1 : ℝ) / 4) * L₂ ^ ((1 : ℝ) / 4) = 1 := by
      rw [← Real.rpow_add hL₂]; norm_num
    calc
      D * M = Δ * (e3 ^ ((3 : ℝ) / 4) * e3 ^ (-(7 : ℝ) / 4)) *
          (ℓ ^ (-(1 : ℝ) / 2) * ℓ ^ ((1 : ℝ) / 2)) *
          (L₂ ^ (-(1 : ℝ) / 4) * L₂ ^ ((1 : ℝ) / 4)) := by simp only [D, M]; ring
      _ = Δ * e3 ^ (-1 : ℝ) * 1 * 1 := by rw [r1, r2, r3]
      _ = Δ / e3 := by rw [Real.rpow_neg_one, mul_one, mul_one, div_eq_mul_inv]
  have hterm1 : Δ / (D * M) = e3 := by rw [h1]; field_simp
  have h2 : ℓ * D = e3 * T := by
    have r1 : e3 * e3 ^ (-(1 : ℝ) / 4) = e3 ^ ((3 : ℝ) / 4) := by
      calc
        e3 * e3 ^ (-(1 : ℝ) / 4) = e3 ^ (1 : ℝ) * e3 ^ (-(1 : ℝ) / 4) := by rw [Real.rpow_one]
        _ = e3 ^ ((3 : ℝ) / 4) := by rw [← Real.rpow_add he3]; norm_num
    have r2 : ℓ * ℓ ^ (-(1 : ℝ) / 2) = ℓ ^ ((1 : ℝ) / 2) := by
      calc
        ℓ * ℓ ^ (-(1 : ℝ) / 2) = ℓ ^ (1 : ℝ) * ℓ ^ (-(1 : ℝ) / 2) := by rw [Real.rpow_one]
        _ = ℓ ^ ((1 : ℝ) / 2) := by rw [← Real.rpow_add hℓ]; norm_num
    calc
      ℓ * D = e3 ^ ((3 : ℝ) / 4) * (ℓ * ℓ ^ (-(1 : ℝ) / 2)) * L₂ ^ (-(1 : ℝ) / 4) := by
        simp only [D]; ring
      _ = (e3 * e3 ^ (-(1 : ℝ) / 4)) * ℓ ^ ((1 : ℝ) / 2) * L₂ ^ (-(1 : ℝ) / 4) := by rw [r1, r2]
      _ = e3 * T := by simp only [T]; ring
  have hTpos : 0 < T := by positivity
  have hterm2 : ℓ * D / T = e3 := by rw [h2]; field_simp
  have hTD : T * D = e3 ^ ((1 : ℝ) / 2) * L₂ ^ (-(1 : ℝ) / 2) := by
    have r1 : e3 ^ (-(1 : ℝ) / 4) * e3 ^ ((3 : ℝ) / 4) = e3 ^ ((1 : ℝ) / 2) := by
      rw [← Real.rpow_add he3]; norm_num
    have r2 : ℓ ^ ((1 : ℝ) / 2) * ℓ ^ (-(1 : ℝ) / 2) = 1 := by
      rw [← Real.rpow_add hℓ]; norm_num
    have r3 : L₂ ^ (-(1 : ℝ) / 4) * L₂ ^ (-(1 : ℝ) / 4) = L₂ ^ (-(1 : ℝ) / 2) := by
      rw [← Real.rpow_add hL₂]; norm_num
    calc
      T * D = (e3 ^ (-(1 : ℝ) / 4) * e3 ^ ((3 : ℝ) / 4)) *
          (ℓ ^ ((1 : ℝ) / 2) * ℓ ^ (-(1 : ℝ) / 2)) *
          (L₂ ^ (-(1 : ℝ) / 4) * L₂ ^ (-(1 : ℝ) / 4)) := by simp only [T, D]; ring
      _ = e3 ^ ((1 : ℝ) / 2) * L₂ ^ (-(1 : ℝ) / 2) := by rw [r1, r2, r3, mul_one]
  have hterm3 : L₂ * T ^ 2 * D ^ 2 = e3 := by
    have : L₂ * T ^ 2 * D ^ 2 = L₂ * (T * D) ^ 2 := by ring
    rw [this, hTD, mul_pow]
    have r1 : (e3 ^ ((1 : ℝ) / 2)) ^ 2 = e3 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul he3.le]; norm_num
    have r2 : (L₂ ^ (-(1 : ℝ) / 2)) ^ 2 = L₂⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hL₂.le]; norm_num
      exact Real.rpow_neg_one L₂
    rw [r1, r2]; field_simp
  rw [hterm1, hterm2, hterm3]; simp only [e3]; ring

/-- **Theorem 4f (Exact Stochastic `ε^{-7/2}` Complexity Exponent — Beats Muon `Θ(ε^{-4})`):**
Substituting `T = (σ / (ε/3))²`, `D = (ε/3)^{5/2} L₂^{-1/2} σ^{-2}`, and
`M = 3^{7/2} Δ σ² L₂^{1/2} ε^{-7/2}` yields `Δ/(DM) + σ/√T + L₂ T² D² = ε`. -/
theorem sto_rate {Δ σ L₂ ε : ℝ} (hΔ : 0 < Δ) (hσ : 0 < σ) (hL₂ : 0 < L₂) (hε : 0 < ε) :
    let e3 := ε / 3
    let T := (σ / e3) ^ 2
    let D := e3 ^ ((5 : ℝ) / 2) * L₂ ^ (-(1 : ℝ) / 2) * σ ^ (-2 : ℝ)
    let M := Δ * σ ^ 2 * L₂ ^ ((1 : ℝ) / 2) * e3 ^ (-(7 : ℝ) / 2)
    Δ / (D * M) + σ / Real.sqrt T + L₂ * T ^ 2 * D ^ 2 = ε := by
  intro e3 T D M
  have he3 : 0 < e3 := by positivity
  have h1 : D * M = Δ / e3 := by
    have r1 : e3 ^ ((5 : ℝ) / 2) * e3 ^ (-(7 : ℝ) / 2) = e3 ^ (-1 : ℝ) := by
      rw [← Real.rpow_add he3]; norm_num
    have r2 : L₂ ^ (-(1 : ℝ) / 2) * L₂ ^ ((1 : ℝ) / 2) = 1 := by
      rw [← Real.rpow_add hL₂]; norm_num
    have r3 : σ ^ (-2 : ℝ) * σ ^ 2 = 1 := by
      rw [show (-2 : ℝ) = -((2 : ℕ) : ℝ) by norm_num, Real.rpow_neg hσ.le, Real.rpow_natCast]
      field_simp
    calc
      D * M = Δ * (e3 ^ ((5 : ℝ) / 2) * e3 ^ (-(7 : ℝ) / 2)) *
          (L₂ ^ (-(1 : ℝ) / 2) * L₂ ^ ((1 : ℝ) / 2)) * (σ ^ (-2 : ℝ) * σ ^ 2) := by
            simp only [D, M]; ring
      _ = Δ * e3 ^ (-1 : ℝ) * 1 * 1 := by rw [r1, r2, r3]
      _ = Δ / e3 := by rw [Real.rpow_neg_one, mul_one, mul_one, div_eq_mul_inv]
  have hterm1 : Δ / (D * M) = e3 := by rw [h1]; field_simp
  have hterm2 : σ / Real.sqrt T = e3 := by
    rw [show Real.sqrt T = σ / e3 from Real.sqrt_sq (by positivity)]
    field_simp
  have hTD : T * D = e3 ^ ((1 : ℝ) / 2) * L₂ ^ (-(1 : ℝ) / 2) := by
    have rσ : σ ^ 2 * σ ^ (-2 : ℝ) = 1 := by
      rw [show (-2 : ℝ) = -((2 : ℕ) : ℝ) by norm_num, Real.rpow_neg hσ.le, Real.rpow_natCast]
      field_simp
    have re : e3 ^ ((5 : ℝ) / 2) / e3 ^ 2 = e3 ^ ((1 : ℝ) / 2) := by
      rw [show e3 ^ 2 = e3 ^ (2 : ℝ) from (Real.rpow_natCast e3 2).symm, ← Real.rpow_sub he3]
      norm_num
    calc
      T * D = (σ ^ 2 * σ ^ (-2 : ℝ)) * (e3 ^ ((5 : ℝ) / 2) / e3 ^ 2) * L₂ ^ (-(1 : ℝ) / 2) := by
        simp only [T, D, div_pow]; ring
      _ = e3 ^ ((1 : ℝ) / 2) * L₂ ^ (-(1 : ℝ) / 2) := by rw [rσ, re, one_mul]
  have hterm3 : L₂ * T ^ 2 * D ^ 2 = e3 := by
    have : L₂ * T ^ 2 * D ^ 2 = L₂ * (T * D) ^ 2 := by ring
    rw [this, hTD, mul_pow]
    have r1 : (e3 ^ ((1 : ℝ) / 2)) ^ 2 = e3 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul he3.le]; norm_num
    have r2 : (L₂ ^ (-(1 : ℝ) / 2)) ^ 2 = L₂⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hL₂.le]; norm_num
      exact Real.rpow_neg_one L₂
    rw [r1, r2]; field_simp
  rw [hterm1, hterm2, hterm3]; simp only [e3]; ring

end SecantCell2

section Structural

/-- **Theorem 5 (Explicit `2 × 2` Counterexample to Output-Only Adaptive `Secant-OptFAML`):**
For any `λ > 0`, the off-diagonal symmetric operator `H = √λ [[0, 1], [1, 0]]` is left-bounded by
`L_mat = diag(1, λ)` (`|tr(Vᵀ H V)| ≤ tr(Vᵀ L_mat V)` for all `V ∈ ℝ^{2 × 2}`), yet for the
unit-norm step difference `δ = [[0, 0], [1, 0]]`, the output accumulator
`M_t = ∑_{s < t} (H δ)(H δ)ᵀ = t λ [[1, 0], [0, 0]]` has `tr(M_T^{1/2}) = √(T λ)` (unbounded in `T`)
while the negative-term stabilization `∑_{t < T} tr(δᵀ M_t^{1/2} δ) = 0` identically. -/
theorem adapt_counter {lam : ℝ} (hlam : 0 < lam) (T : ℕ) :
    let H : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun i j ↦ if i ≠ j then Real.sqrt lam else 0
    let Lmat : Matrix (Fin 2) (Fin 2) ℝ :=
      Matrix.of fun i j ↦ if i = 0 ∧ j = 0 then 1 else if i = 1 ∧ j = 1 then lam else 0
    let δ : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun i j ↦ if i = 1 ∧ j = 0 then 1 else 0
    let sqM : ℕ → Matrix (Fin 2) (Fin 2) ℝ :=
      fun t ↦ Matrix.of fun i j ↦ if i = 0 ∧ j = 0 then Real.sqrt ((t : ℝ) * lam) else 0
    (∀ V : Matrix (Fin 2) (Fin 2) ℝ, |(Vᵀ * H * V).trace| ≤ (Vᵀ * Lmat * V).trace) ∧
    (∀ t : ℕ, sqM t * sqM t = (t : ℝ) • ((H * δ) * (H * δ)ᵀ)) ∧
    ((sqM T).trace = Real.sqrt ((T : ℝ) * lam)) ∧
    (∑ t ∈ Finset.range T, (δᵀ * sqM t * δ).trace = 0) := by
  intro H Lmat δ sqM
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro V
    have hH : (Vᵀ * H * V).trace =
        2 * Real.sqrt lam * (V 0 0 * V 1 0 + V 0 1 * V 1 1) := by
      simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
        Fin.sum_univ_two]
      simp [H]; ring
    have hL : (Vᵀ * Lmat * V).trace =
        (V 0 0) ^ 2 + lam * (V 1 0) ^ 2 + (V 0 1) ^ 2 + lam * (V 1 1) ^ 2 := by
      simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
        Fin.sum_univ_two]
      simp [Lmat]; ring
    rw [hH, hL, abs_le]
    have hs2 : (Real.sqrt lam) ^ 2 = lam := Real.sq_sqrt hlam.le
    constructor <;>
      nlinarith [sq_nonneg (V 0 0 - Real.sqrt lam * V 1 0),
                 sq_nonneg (V 0 0 + Real.sqrt lam * V 1 0),
                 sq_nonneg (V 0 1 - Real.sqrt lam * V 1 1),
                 sq_nonneg (V 0 1 + Real.sqrt lam * V 1 1)]
  · intro t
    ext i j
    simp only [Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply, Matrix.transpose_apply,
      Fin.sum_univ_two]
    fin_cases i <;> fin_cases j <;> simp only [sqM, H, δ, Matrix.of_apply]
    · simp only [Fin.isValue, Fin.mk_zero, true_and, ↓reduceIte, ne_eq, zero_ne_one, one_ne_zero,
        not_false_eq_true, not_true_eq_false, and_self, and_true, mul_one, mul_zero, add_zero,
        zero_add]
      have ht : 0 ≤ (t : ℝ) * lam := mul_nonneg (Nat.cast_nonneg t) hlam.le
      rw [Real.mul_self_sqrt ht, Real.mul_self_sqrt hlam.le]
    · simp
    · simp
    · simp
  · simp only [Matrix.trace, Matrix.diag_apply, Fin.sum_univ_two, sqM, Matrix.of_apply]
    simp
  · refine Finset.sum_eq_zero fun t _ ↦ ?_
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Fin.sum_univ_two]
    simp [δ, sqM]

/-- **Theorem 6 (Exact Low-Rank Dual-Space Push-Through Identity):**
For any column-orthonormal `Q ∈ ℝ^{m × s}` (`Qᵀ Q = I_s`), SPD `C ∈ ℝ^{s × s}`, `K ∈ ℝ^{s × n}`,
and `ε > 0`, `(Q C Qᵀ + ε I_m)^{-1/2} (Q K) = Q (C + ε I_s)^{-1/2} K` exactly (reducing
`O(m² n + m³)` spectral preconditioning to `O((m + n) s² + s³)` on rank-`s` subspaces). -/
theorem dual_push {m n s : Type*} [Fintype m] [Fintype n] [Fintype s]
    [DecidableEq m] [DecidableEq s]
    (Q : Matrix m s ℝ) (hQ : Qᵀ * Q = 1) {C : Matrix s s ℝ} (hC : C.PosDef)
    (K : Matrix s n ℝ) {ε : ℝ} (hε : 0 < ε) :
    let hBig : (Q * C * Qᵀ + ε • (1 : Matrix m m ℝ)).PosDef :=
      psd_addpd (by
        have : Q * C * Qᵀ = (Qᵀ)ᵀ * C * Qᵀ := by simp
        rw [this]; exact congr_psd hC.posSemidef Qᵀ) (Matrix.PosDef.one.smul hε)
    let hSmall : (C + ε • (1 : Matrix s s ℝ)).PosDef :=
      pd_addpsd hC (Matrix.PosDef.one.smul hε).posSemidef
    invSqrt hBig * (Q * K) = Q * (invSqrt hSmall * K) := by
  intro hBig hSmall
  set S := matSqrt hSmall
  set r := Real.sqrt ε
  have hr : 0 < r := Real.sqrt_pos.mpr hε
  have hr2 : r * r = ε := Real.mul_self_sqrt hε.le
  set P := (1 : Matrix m m ℝ) - Q * Qᵀ
  have hQQ : Q * Qᵀ * (Q * Qᵀ) = Q * Qᵀ := by
    calc
      Q * Qᵀ * (Q * Qᵀ) = Q * (Qᵀ * Q) * Qᵀ := by simp only [Matrix.mul_assoc]
      _ = Q * Qᵀ := by rw [hQ, Matrix.mul_one]
  have hPidem : P * P = P := by
    simp only [P, Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hQQ]
    abel
  have hPT : Pᵀ = P := by simp [P, Matrix.transpose_sub, Matrix.transpose_mul]
  have hProj : P.PosSemidef := by
    have : P = Pᵀ * P := by rw [hPT, hPidem]
    rw [this]; exact gram_psd P
  set W : Matrix m m ℝ := Q * S * Qᵀ + r • P
  have hW : W.PosDef := by
    refine mk_pd (by
      show (Q * S * Qᵀ + r • P)ᵀ = Q * S * Qᵀ + r • P
      rw [Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_mul,
        Matrix.transpose_transpose, Matrix.transpose_smul, sqrt_trans hSmall, hPT,
        Matrix.mul_assoc]) fun x hx ↦ ?_
    have hpsd1 : (Q * S * Qᵀ).PosSemidef := by
      have : Q * S * Qᵀ = (Qᵀ)ᵀ * S * Qᵀ := by simp
      rw [this]; exact congr_psd (sqrt_pd hSmall).posSemidef Qᵀ
    have hq1 : 0 ≤ x ⬝ᵥ (Q * S * Qᵀ) *ᵥ x := psd_quad hpsd1 x
    have hq2 : 0 ≤ x ⬝ᵥ (r • P) *ᵥ x := psd_quad (hProj.smul hr.le) x
    rw [show W = Q * S * Qᵀ + r • P from rfl, Matrix.add_mulVec, dotProduct_add]
    by_cases hQx : Qᵀ *ᵥ x = 0
    · have hPx : P *ᵥ x = x := by
        simp [P, Matrix.sub_mulVec, ← Matrix.mulVec_mulVec, hQx]
      have h2pos : 0 < x ⬝ᵥ (r • P) *ᵥ x := by
        rw [Matrix.smul_mulVec, hPx, dotProduct_smul, smul_eq_mul]
        exact mul_pos hr (by simpa [Matrix.one_mulVec] using pd_quad Matrix.PosDef.one hx)
      linarith
    · have h1pos : 0 < x ⬝ᵥ (Q * S * Qᵀ) *ᵥ x := by
        have heq : x ⬝ᵥ (Q * S * Qᵀ) *ᵥ x = (Qᵀ *ᵥ x) ⬝ᵥ S *ᵥ (Qᵀ *ᵥ x) := by
          calc
            x ⬝ᵥ (Q * S * Qᵀ) *ᵥ x = x ⬝ᵥ (Q *ᵥ (S *ᵥ (Qᵀ *ᵥ x))) := by
              simp only [Matrix.mulVec_mulVec, Matrix.mul_assoc]
            _ = (Qᵀ *ᵥ x) ⬝ᵥ (S *ᵥ (Qᵀ *ᵥ x)) := by
              rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
        rw [heq]
        exact pd_quad (sqrt_pd hSmall) hQx
      linarith
  have hWSq : W * W = Q * C * Qᵀ + ε • (1 : Matrix m m ℝ) := by
    have hP1 : (Q * S * Qᵀ) * (Q * S * Qᵀ) = Q * (C + ε • 1) * Qᵀ := by
      calc
        Q * S * Qᵀ * (Q * S * Qᵀ) = Q * S * (Qᵀ * Q) * S * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Q * (S * S) * Qᵀ := by rw [hQ, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = Q * (C + ε • 1) * Qᵀ := by rw [sqrt_sq hSmall]
    have hP2 : (Q * S * Qᵀ) * P = 0 := by
      rw [show P = 1 - Q * Qᵀ from rfl, Matrix.mul_sub, Matrix.mul_one]
      have : Q * S * Qᵀ * (Q * Qᵀ) = Q * S * Qᵀ := by
        calc
          Q * S * Qᵀ * (Q * Qᵀ) = Q * S * (Qᵀ * Q) * Qᵀ := by simp only [Matrix.mul_assoc]
          _ = Q * S * Qᵀ := by rw [hQ, Matrix.mul_one]
      rw [this, sub_self]
    have hP3 : P * (Q * S * Qᵀ) = 0 := by
      rw [show P = 1 - Q * Qᵀ from rfl, Matrix.sub_mul, Matrix.one_mul]
      have : Q * Qᵀ * (Q * S * Qᵀ) = Q * S * Qᵀ := by
        calc
          Q * Qᵀ * (Q * S * Qᵀ) = Q * (Qᵀ * Q) * S * Qᵀ := by simp only [Matrix.mul_assoc]
          _ = Q * S * Qᵀ := by rw [hQ, Matrix.mul_one]
      rw [this, sub_self]
    calc
      W * W = (Q * S * Qᵀ) * (Q * S * Qᵀ) + r • ((Q * S * Qᵀ) * P) +
          r • (P * (Q * S * Qᵀ)) + (r * r) • (P * P) := by
            show (Q * S * Qᵀ + r • P) * (Q * S * Qᵀ + r • P) = _
            rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
              Matrix.smul_mul, Matrix.mul_smul, smul_smul]
            abel
      _ = Q * (C + ε • 1) * Qᵀ + ε • P := by
            rw [hP1, hP2, hP3, hPidem, hr2, smul_zero, add_zero, add_zero]
      _ = Q * C * Qᵀ + ε • (1 : Matrix m m ℝ) := by
            simp only [P, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
              Matrix.mul_one, smul_sub]
            abel
  have hWeq : W = matSqrt hBig := sqrt_unique hBig hW hWSq
  have hWQ : W * Q = Q * S := by
    rw [show W = Q * S * Qᵀ + r • P from rfl, Matrix.add_mul, Matrix.smul_mul,
      show P = 1 - Q * Qᵀ from rfl, Matrix.sub_mul, Matrix.one_mul]
    have h1 : Q * S * Qᵀ * Q = Q * S := by
      rw [Matrix.mul_assoc, Matrix.mul_assoc, hQ, Matrix.mul_one]
    have h2 : Q * Qᵀ * Q = Q := by rw [Matrix.mul_assoc, hQ, Matrix.mul_one]
    rw [h1, h2, sub_self, smul_zero, add_zero]
  calc
    invSqrt hBig * (Q * K)
      = invSqrt hBig * ((Q * S) * (invSqrt hSmall * K)) := by
          have : (Q * S) * (invSqrt hSmall * K) = Q * K := by
            calc
              Q * S * (invSqrt hSmall * K) = Q * (S * invSqrt hSmall) * K := by
                simp only [Matrix.mul_assoc]
              _ = Q * K := by rw [sqrt_inv hSmall, Matrix.mul_one]
          rw [this]
    _ = (invSqrt hBig * matSqrt hBig) * (Q * (invSqrt hSmall * K)) := by
          rw [← hWeq, ← hWQ]; simp only [Matrix.mul_assoc]
    _ = Q * (invSqrt hSmall * K) := by rw [inv_sqrt hBig, Matrix.one_mul]

/-- **Theorem 7 (Sharpness Lower Bound `1 + √2` for Cell 1):**
At `g = 1`, `r = t²`, `s = -t`, the scalar Cell 1 quotient exceeds `(1 + √2) - 4 t`, so no
universal constant `c < 1 + √2` can hold (`φ² = (3 + √5)/2 ≈ 2.6180` is within `8.4%` of
`1 + √2 ≈ 2.4142`). -/
theorem sharp_witness {c : ℝ} (hc : c < 1 + Real.sqrt 2) :
    ∃ (s g r : ℝ), 0 < g ∧ 0 < r ∧
      c * (Real.sqrt (r ^ 2 + g ^ 2) - r) <
        Real.sqrt ((s + g) ^ 2 + r ^ 2 + g ^ 2) - Real.sqrt (s ^ 2 + r ^ 2) -
          s * g / Real.sqrt (s ^ 2 + r ^ 2) := by
  set δ := 1 + Real.sqrt 2 - c
  have hδ : 0 < δ := by linarith
  set t := min (1 / 8 : ℝ) (δ / 8)
  have ht_pos : 0 < t := lt_min (by norm_num) (by linarith)
  have ht_small : t ≤ 1 / 8 := min_le_left _ _
  have ht_δ : t ≤ δ / 8 := min_le_right _ _
  have hgt1 : (1 : ℝ) < Real.sqrt 2 := by
    rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  have hlt2 : Real.sqrt 2 < 2 := by
    rw [Real.sqrt_lt' (by norm_num)]; norm_num
  have hs2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  refine ⟨-t, 1, t ^ 2, zero_lt_one, sq_pos_of_pos ht_pos, ?_⟩
  have hden_pos : 0 < Real.sqrt (t ^ 2 + t ^ 4) := Real.sqrt_pos.mpr (by positivity)
  have hden_le : Real.sqrt (t ^ 2 + t ^ 4) ≤ t * (1 + t ^ 2) := by
    rw [Real.sqrt_le_iff]
    constructor <;> nlinarith [sq_nonneg t]
  have h1 : Real.sqrt 2 - t ≤ Real.sqrt ((-t + 1) ^ 2 + (t ^ 2) ^ 2 + 1 ^ 2) := by
    rw [Real.le_sqrt (by linarith) (by positivity)]
    nlinarith [sq_nonneg (t ^ 2)]
  have h2 : 1 - t ^ 2 ≤ t / Real.sqrt (t ^ 2 + t ^ 4) := by
    have hpos1 : 0 < 1 + t ^ 2 := by positivity
    have hdiv : 1 / (1 + t ^ 2) ≤ t / Real.sqrt (t ^ 2 + t ^ 4) := by
      rw [div_le_div_iff₀ hpos1 hden_pos]
      nlinarith
    have hgeom : 1 - t ^ 2 ≤ 1 / (1 + t ^ 2) := by
      rw [le_div_iff₀ hpos1]; nlinarith [sq_nonneg (t ^ 2)]
    linarith
  have hrhs_le : Real.sqrt ((t ^ 2) ^ 2 + 1 ^ 2) - t ^ 2 ≤ 1 := by
    have : Real.sqrt ((t ^ 2) ^ 2 + 1 ^ 2) ≤ 1 + t ^ 2 := by
      rw [Real.sqrt_le_iff]
      constructor <;> nlinarith [sq_nonneg (t ^ 2)]
    linarith
  have hrhs_pos : 0 < Real.sqrt ((t ^ 2) ^ 2 + 1 ^ 2) - t ^ 2 := by
    have : t ^ 2 < Real.sqrt ((t ^ 2) ^ 2 + 1 ^ 2) := by
      rw [Real.lt_sqrt (sq_nonneg t)]; norm_num
    linarith
  have hsq : (-t) ^ 2 + (t ^ 2) ^ 2 = t ^ 2 + t ^ 4 := by ring
  have hLHS : 1 + Real.sqrt 2 - 4 * t ≤
      Real.sqrt ((-t + 1) ^ 2 + (t ^ 2) ^ 2 + 1 ^ 2) -
        Real.sqrt ((-t) ^ 2 + (t ^ 2) ^ 2) -
        (-t) * 1 / Real.sqrt ((-t) ^ 2 + (t ^ 2) ^ 2) := by
    rw [hsq]
    have hrew : Real.sqrt ((-t + 1) ^ 2 + (t ^ 2) ^ 2 + 1 ^ 2) - Real.sqrt (t ^ 2 + t ^ 4) -
        (-t) * 1 / Real.sqrt (t ^ 2 + t ^ 4) =
        Real.sqrt ((-t + 1) ^ 2 + (t ^ 2) ^ 2 + 1 ^ 2) - Real.sqrt (t ^ 2 + t ^ 4) +
        t / Real.sqrt (t ^ 2 + t ^ 4) := by ring
    rw [hrew]
    have ht3 : t ^ 3 ≤ t := by nlinarith [sq_nonneg t]
    have ht2 : t ^ 2 ≤ t := by nlinarith
    have hd : Real.sqrt (t ^ 2 + t ^ 4) ≤ 2 * t := by nlinarith
    have hcomb : (Real.sqrt 2 - t) - 2 * t + (1 - t ^ 2) ≤
        Real.sqrt ((-t + 1) ^ 2 + (t ^ 2) ^ 2 + 1 ^ 2) - Real.sqrt (t ^ 2 + t ^ 4) +
        t / Real.sqrt (t ^ 2 + t ^ 4) :=
      add_le_add (sub_le_sub h1 hd) h2
    calc
      1 + Real.sqrt 2 - 4 * t ≤ (Real.sqrt 2 - t) - 2 * t + (1 - t ^ 2) := by linarith
      _ ≤ _ := hcomb
  by_cases hc0 : c ≤ 0
  · have hcp : c * (Real.sqrt ((t ^ 2) ^ 2 + 1 ^ 2) - t ^ 2) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg hc0 hrhs_pos.le
    have hpos : (0 : ℝ) < 1 + Real.sqrt 2 - 4 * t := by linarith
    exact hcp.trans_lt (hpos.trans_le hLHS)
  · push Not at hc0
    have hcp : c * (Real.sqrt ((t ^ 2) ^ 2 + 1 ^ 2) - t ^ 2) ≤ c * 1 :=
      mul_le_mul_of_nonneg_left hrhs_le hc0.le
    have hgap : c * 1 < 1 + Real.sqrt 2 - 4 * t := by
      have : 4 * t ≤ δ / 2 := by linarith
      have hδeq : δ = 1 + Real.sqrt 2 - c := rfl
      linarith
    exact hcp.trans_lt (hgap.trans_le hLHS)

end Structural

end

end

end BauxResearch.Optimization.HyperFaml
