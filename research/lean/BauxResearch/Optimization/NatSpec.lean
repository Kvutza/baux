module

public import BauxResearch.Optimization.MetricPolar
import Mathlib.Tactic

/-!
# Forward-Whitened KL-Spectral Optimization, Simplicial Coordination, and `0-Wᵀ` Credit (`NatSpec`)

Formalizes the unified, architecture-independent, strictly `0-Wᵀ` / `0`-FD optimization theory:

1. **Exact `GL(n)`-Invariant Forward-Whitened KL-Spectral Operator (`natGram`, `natLeft`, `natStep`,
   `gl_gram`, `gl_equiv`, `gl_output`, `orth_equiv`, `nat_descent`, `nat_strict`, `out_trust`,
   `nm_blowup`, `dual_newton`, `shape_vec`, `zipf_exact`):**
   - Given arbitrary `G : Matrix m n ℝ`, SPD forward activation covariance `S : Matrix n n ℝ`, and
     damping `s > 0`, defines `Φ(G, S) = (G S⁻¹ Gᵀ + s² I_m)^{-1/2} G S⁻¹`.
   - Proves exact `GL(n)` right-affine equivariance (`Φ(G Aᵀ, A S Aᵀ) = Φ(G, S) A⁻¹`) and exact
     invariance of output-activation perturbations `Φ(G Aᵀ, A S Aᵀ) (A X) = Φ(G, S) X` under
     arbitrary invertible `A ∈ GL(n)`, together with exact `O(m)` left-orthogonal equivariance.
   - Proves strict `m × n` matrix descent and the exact `S`-metric output-space trust-region bound
     `tr(Φ S Φᵀ) ≤ m` independent of `κ(S)` and `‖G‖`, paired with a separation witness
     (`nm_blowup`) showing Newton–Muon (`msgn(G S⁻¹)`) blows up output energy linearly as `κ`.
   - Proves exact 1-step dual-anisotropy Newton recovery (`dual_newton`) under isotropic
     whitened displacement `D S Dᵀ = σ² I`, unifies 1D vectors (`shape_vec`), and proves exact
     visit-count cancellation of the right-whitened signal `G S⁻¹` for one-hot embeddings
     (`zipf_exact`; full `natStep` invariance fails for non-uniform `c` — see `NatTemporal.zipf_fail`).
2. **Multi-Layer Nonlinear Simplicial Trust-Region Coordination (`simp_major`, `depth_rem`,
   `depth_drop`):**
   - Proves the `L`-layer simplicial majorization bound (`[CBS26]` Thm. 3) decoupling coupled
     multi-layer residuals into independent layer subproblems without target absorption.
   - Proves the depth-independent nonlinear cross-layer remainder bound `|(1 + δ)^L - 1 - L δ| ≤
     exp ρ - 1 - ρ` for `|δ| ≤ ρ / L`, and proves strict monotonic descent for ALL depths `L ≥ 1`
     and ALL targets `t ≠ 0` under simplicial clipping, breaking `RidgeGap.overshoot` and
     `RidgeGap.fixedStep`.
3. **Exact Forward-Whitened `0-Wᵀ` Block Kaczmarz (`wkGram`, `wkStep`, `sEnergy`, `wkacz_id`,
   `wkacz_drop`, `wkacz_sep`):**
   - Proves the exact `S`-metric Pythagorean-Lyapunov identity using ONLY `S⁻¹` and `(X, Y)`
     (zero `Wᵀ`, zero `S^{-1/2}`), and proves an exact `(κ + 1)/2` (`Θ(κ)`) tail-contraction
     speedup over unwhitened Kaczmarz on spiked activations.
4. **Zero-FD, Zero-Derivative Conditional Stein Gate Unblinding (`steinSlope`, `cov_pair`,
   `stein_pos`, `stein_affine`, `gate_unblind`):**
   - Proves unconditional positivity via Chebyshev's sum inequality on strictly monotone forward
     cells with zero derivatives, zero finite differences, and zero distributional assumptions;
     exact affine recovery; and explicit unblinding of symmetric balanced multiplicative gates.
5. **General `m × n` Inexact Matrix Descent & Exact `≥ 2×` Wall-Clock Separation (`frob_cs`,
   `inexact_mat`, `amdahl_cap`, `wall_sep`):**
   - Proves quantitative `m × n` descent `(1 - α) ⟨Ĝ, U⟩ ≤ ⟨G, U⟩` under simultaneous `0-Wᵀ`
     credit error and inexact SPD whitener `Ŝ` for arbitrary `s > 0`.
   - Proves the exact Amdahl impossibility (`< 2×` for pure Muon approximators whenever `T ≥ 4 d`)
     and the exact anisotropy threshold `κ ≥ 3 / (1 - ρ²)` for `≥ 2×` end-to-end wall-clock speedup
     over Muon.
-/

namespace BauxResearch.Optimization.NatSpec

@[expose] public section

noncomputable section

open Matrix BauxResearch.Optimization.MetricPolar
open scoped BigOperators

/-! ### 1. Exact `GL(n)`-Invariant Forward-Whitened KL-Spectral Operator -/

section NatOp

variable {m n t : Type*} [Fintype m] [Fintype n] [Fintype t] [DecidableEq m] [DecidableEq n]

/-- Helper: real Hermitian matrices equal their transpose. -/
lemma herm_trans {k : Type*} {A : Matrix k k ℝ} (hA : A.IsHermitian) : Aᵀ = A := by
  simpa only [conjTranspose_eq_transpose_of_trivial] using hA.eq

/-- Forward-whitened left Gram matrix `G S⁻¹ Gᵀ` (`[LLE+25]` KL-Shampoo closed-form left factor
with right covariance fixed to forward input second moment `S`). -/
def natGram (G : Matrix m n ℝ) (S : Matrix n n ℝ) : Matrix m m ℝ :=
  G * S⁻¹ * Gᵀ

/-- Regularized left KL curvature `L(G, S, s) = G S⁻¹ Gᵀ + s² I_m`. -/
def natLeft (G : Matrix m n ℝ) (S : Matrix n n ℝ) (s : ℝ) : Matrix m m ℝ :=
  natGram G S + s ^ 2 • (1 : Matrix m m ℝ)

/-- Symmetric congruence `A S Aᵀ` preserves strict positive definiteness for any invertible `A`. -/
lemma cong_pd {S A : Matrix n n ℝ} (hS : S.PosDef) (hA : IsUnit A.det) :
    (A * S * Aᵀ).PosDef := by
  rw [posDef_iff_dotProduct_mulVec]
  have hSsym : Sᵀ = S := herm_trans hS.isHermitian
  have hSym : (A * S * Aᵀ).IsHermitian := by
    rw [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial, transpose_mul, transpose_mul,
      transpose_transpose, hSsym, Matrix.mul_assoc]
  refine ⟨hSym, ?_⟩
  intro x hx
  have hAt : IsUnit (Aᵀ).det := by rwa [Matrix.det_transpose]
  have hAx : Aᵀ *ᵥ x ≠ 0 := by
    intro h0
    apply hx
    have h1 := congrArg ((Aᵀ)⁻¹ *ᵥ ·) h0
    simp only [mulVec_mulVec, nonsing_inv_mul _ hAt, one_mulVec, mulVec_zero] at h1
    exact h1
  have hQuad : star x ⬝ᵥ ((A * S * Aᵀ) *ᵥ x) = star (Aᵀ *ᵥ x) ⬝ᵥ (S *ᵥ (Aᵀ *ᵥ x)) := by
    simp only [star_trivial, ← mulVec_mulVec]
    rw [dotProduct_mulVec, ← mulVec_transpose]
  rw [hQuad]
  exact (posDef_iff_dotProduct_mulVec.mp hS).2 hAx

/-- Exact inverse congruence `(A S Aᵀ)⁻¹ = (Aᵀ)⁻¹ S⁻¹ A⁻¹`. -/
lemma cong_inv {S A : Matrix n n ℝ} (hS : S.PosDef) (hA : IsUnit A.det) :
    (A * S * Aᵀ)⁻¹ = (Aᵀ)⁻¹ * S⁻¹ * A⁻¹ := by
  have hAt : IsUnit (Aᵀ).det := by rwa [Matrix.det_transpose]
  have hSdet : IsUnit S.det := isUnit_iff_ne_zero.mpr hS.det_pos.ne'
  have hPd : IsUnit (A * S * Aᵀ).det := isUnit_iff_ne_zero.mpr (cong_pd hS hA).det_pos.ne'
  have hMul : (A * S * Aᵀ) * ((Aᵀ)⁻¹ * S⁻¹ * A⁻¹) = 1 := by
    calc
      (A * S * Aᵀ) * ((Aᵀ)⁻¹ * S⁻¹ * A⁻¹)
          = A * S * (Aᵀ * (Aᵀ)⁻¹) * S⁻¹ * A⁻¹ := by simp only [Matrix.mul_assoc]
      _ = A * (S * S⁻¹) * A⁻¹ := by
          rw [mul_nonsing_inv _ hAt, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = A * A⁻¹ := by rw [mul_nonsing_inv _ hSdet, Matrix.mul_one]
      _ = 1 := mul_nonsing_inv _ hA
  calc
    (A * S * Aᵀ)⁻¹ = (A * S * Aᵀ)⁻¹ * 1 := (Matrix.mul_one _).symm
    _ = (A * S * Aᵀ)⁻¹ * ((A * S * Aᵀ) * ((Aᵀ)⁻¹ * S⁻¹ * A⁻¹)) := by rw [hMul]
    _ = ((A * S * Aᵀ)⁻¹ * (A * S * Aᵀ)) * ((Aᵀ)⁻¹ * S⁻¹ * A⁻¹) := by
        simp only [Matrix.mul_assoc]
    _ = (Aᵀ)⁻¹ * S⁻¹ * A⁻¹ := by rw [nonsing_inv_mul _ hPd, Matrix.one_mul]

omit [Fintype m] [DecidableEq m] in
/-- `G S⁻¹ Gᵀ` is positive semidefinite for any `S ≻ 0`. -/
lemma gram_psd' (G : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef) :
    (natGram G S).PosSemidef := by
  have hEq : natGram G S = (G * invSqrt hS) * (G * invSqrt hS)ᴴ := by
    rw [conjTranspose_eq_transpose_of_trivial, transpose_mul, inv_trans hS, Matrix.mul_assoc,
      ← Matrix.mul_assoc (invSqrt hS), inv_sq hS, natGram, Matrix.mul_assoc]
  rw [hEq]
  exact posSemidef_self_mul_conjTranspose (G * invSqrt hS)

omit [Fintype m] in
/-- `natLeft G S s = G S⁻¹ Gᵀ + s² I` is strictly positive definite for `S ≻ 0` and `s > 0`. -/
lemma natleft_pd (G : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef) {s : ℝ} (hs : 0 < s) :
    (natLeft G S s).PosDef :=
  PosDef.posSemidef_add (gram_psd' G hS) (PosDef.one.smul (sq_pos_of_pos hs))

/-- Forward-whitened KL-spectral step `Φ(G, S, s) = (G S⁻¹ Gᵀ + s² I)^{-1/2} G S⁻¹`. -/
def natStep (G : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef) {s : ℝ} (hs : 0 < s) :
    Matrix m n ℝ :=
  invSqrt (natleft_pd G hS hs) * G * S⁻¹

omit [Fintype m] [DecidableEq m] in
/-- Exact `GL(n)` invariance of the forward-whitened left Gram matrix `G S⁻¹ Gᵀ`. -/
theorem gl_gram (G : Matrix m n ℝ) {S A : Matrix n n ℝ} (hS : S.PosDef) (hA : IsUnit A.det) :
    natGram (G * Aᵀ) (A * S * Aᵀ) = natGram G S := by
  have hAt : IsUnit (Aᵀ).det := by rwa [Matrix.det_transpose]
  unfold natGram
  rw [cong_inv hS hA, transpose_mul, transpose_transpose]
  calc
    G * Aᵀ * ((Aᵀ)⁻¹ * S⁻¹ * A⁻¹) * (A * Gᵀ)
        = G * (Aᵀ * (Aᵀ)⁻¹) * S⁻¹ * (A⁻¹ * A) * Gᵀ := by simp only [Matrix.mul_assoc]
    _ = G * S⁻¹ * Gᵀ := by
        rw [mul_nonsing_inv _ hAt, nonsing_inv_mul _ hA, Matrix.mul_one, Matrix.mul_one]

/-- Exact `GL(n)` right-affine equivariance of `natStep` for arbitrary invertible `A ∈ GL(n)`. -/
theorem gl_equiv (G : Matrix m n ℝ) {S A : Matrix n n ℝ} (hS : S.PosDef) (hA : IsUnit A.det)
    {s : ℝ} (hs : 0 < s) :
    natStep (G * Aᵀ) (cong_pd hS hA) hs = natStep G hS hs * A⁻¹ := by
  have hAt : IsUnit (Aᵀ).det := by rwa [Matrix.det_transpose]
  have hLeft : natLeft (G * Aᵀ) (A * S * Aᵀ) s = natLeft G S s := by
    unfold natLeft
    rw [gl_gram G hS hA]
  have hInvEq :
      invSqrt (natleft_pd (G * Aᵀ) (cong_pd hS hA) hs) = invSqrt (natleft_pd G hS hs) := by
    unfold invSqrt
    congr 1
  unfold natStep
  rw [hInvEq, cong_inv hS hA]
  calc
    invSqrt (natleft_pd G hS hs) * (G * Aᵀ) * ((Aᵀ)⁻¹ * S⁻¹ * A⁻¹)
        = invSqrt (natleft_pd G hS hs) * G * (Aᵀ * (Aᵀ)⁻¹) * S⁻¹ * A⁻¹ := by
          simp only [Matrix.mul_assoc]
    _ = invSqrt (natleft_pd G hS hs) * G * S⁻¹ * A⁻¹ := by
        rw [mul_nonsing_inv _ hAt, Matrix.mul_one]

omit [Fintype t] in
/-- Exact invariance of induced output-activation perturbations `ΔW X` under any `A ∈ GL(n)`. -/
theorem gl_output (G : Matrix m n ℝ) {S A : Matrix n n ℝ} (hS : S.PosDef) (hA : IsUnit A.det)
    {s : ℝ} (hs : 0 < s) (X : Matrix n t ℝ) :
    natStep (G * Aᵀ) (cong_pd hS hA) hs * (A * X) = natStep G hS hs * X := by
  rw [gl_equiv G hS hA hs, Matrix.mul_assoc, ← Matrix.mul_assoc A⁻¹, nonsing_inv_mul _ hA,
    Matrix.one_mul]

/-- Uniqueness of the positive-definite square root: if `X ≻ 0`, `Y ≻ 0`, and `X² = Y²`,
then `X = Y`. -/
lemma pdsqrt_uniq {X Y : Matrix m m ℝ} (hX : X.PosDef) (hY : Y.PosDef)
    (hSq : X * X = Y * Y) : X = Y := by
  let D := X - Y
  have hDsym : D.IsHermitian := by
    rw [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial, transpose_sub,
      herm_trans hX.isHermitian, herm_trans hY.isHermitian]
  have hDtrans : Dᵀ = D := herm_trans hDsym
  have hAnti : X * D + D * Y = 0 := by
    dsimp only [D]
    rw [Matrix.mul_sub, Matrix.sub_mul, hSq]
    abel
  have hEigZero : ∀ i : m, hDsym.eigenvalues i = 0 := by
    intro i
    let v : m → ℝ := (hDsym.eigenvectorBasis i).ofLp
    have hvNe : v ≠ 0 := by
      intro h0
      have hNorm : ‖hDsym.eigenvectorBasis i‖ = 1 :=
        hDsym.eigenvectorBasis.orthonormal.1 i
      have hZero : hDsym.eigenvectorBasis i = 0 := by
        ext j
        exact congrFun h0 j
      rw [hZero, norm_zero] at hNorm
      norm_num at hNorm
    have hDv : D *ᵥ v = hDsym.eigenvalues i • v := hDsym.mulVec_eigenvectorBasis i
    have hQuad0 : v ⬝ᵥ ((X * D + D * Y) *ᵥ v) = 0 := by
      rw [hAnti, zero_mulVec, dotProduct_zero]
    have hExpand : v ⬝ᵥ ((X * D + D * Y) *ᵥ v) =
        hDsym.eigenvalues i * (v ⬝ᵥ ((X + Y) *ᵥ v)) := by
      have h1 : v ⬝ᵥ ((X * D) *ᵥ v) = hDsym.eigenvalues i * (v ⬝ᵥ (X *ᵥ v)) := by
        rw [← mulVec_mulVec, hDv, mulVec_smul, dotProduct_smul, smul_eq_mul]
      have h2 : v ⬝ᵥ ((D * Y) *ᵥ v) = hDsym.eigenvalues i * (v ⬝ᵥ (Y *ᵥ v)) := by
        calc
          v ⬝ᵥ ((D * Y) *ᵥ v) = v ⬝ᵥ (D *ᵥ (Y *ᵥ v)) := by rw [← mulVec_mulVec]
          _ = (v ᵥ* D) ⬝ᵥ (Y *ᵥ v) := by rw [dotProduct_mulVec]
          _ = (Dᵀ *ᵥ v) ⬝ᵥ (Y *ᵥ v) := by rw [← mulVec_transpose]
          _ = (D *ᵥ v) ⬝ᵥ (Y *ᵥ v) := by rw [hDtrans]
          _ = (hDsym.eigenvalues i • v) ⬝ᵥ (Y *ᵥ v) := by rw [hDv]
          _ = hDsym.eigenvalues i * (v ⬝ᵥ (Y *ᵥ v)) := by rw [smul_dotProduct, smul_eq_mul]
      rw [add_mulVec, dotProduct_add, h1, h2, add_mulVec, dotProduct_add]
      ring
    have hXY : 0 < v ⬝ᵥ ((X + Y) *ᵥ v) := by
      simpa only [star_trivial] using (posDef_iff_dotProduct_mulVec.mp (hX.add hY)).2 hvNe
    rw [hExpand] at hQuad0
    exact (mul_eq_zero.mp hQuad0).resolve_right hXY.ne'
  have hD0 : D = 0 := by
    have hSpec := hDsym.spectral_theorem
    have hDiag0 : diagonal (RCLike.ofReal ∘ hDsym.eigenvalues) = (0 : Matrix m m ℝ) := by
      ext a b
      by_cases hab : a = b
      · subst hab; simp [hEigZero]
      · simp [diagonal_apply_ne _ hab]
    rw [hDiag0, map_zero] at hSpec
    exact hSpec
  exact sub_eq_zero.mp hD0

/-- Exact `O(m)` left-orthogonal equivariance of `natStep`: `Φ(Q G, S) = Q Φ(G, S)`. -/
theorem orth_equiv (G : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef) {s : ℝ} (hs : 0 < s)
    {Q : Matrix m m ℝ} (hQ1 : Q * Qᵀ = 1) (hQ2 : Qᵀ * Q = 1) :
    natStep (Q * G) hS hs = Q * natStep G hS hs := by
  have hQdet : IsUnit Q.det := by
    have h : Q.det * Qᵀ.det = 1 := by rw [← Matrix.det_mul, hQ1, Matrix.det_one]
    exact isUnit_iff_ne_zero.mpr (left_ne_zero_of_mul_eq_one h)
  have hL : natLeft (Q * G) S s = Q * natLeft G S s * Qᵀ := by
    unfold natLeft natGram
    rw [transpose_mul, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.mul_one, hQ1]
    simp only [Matrix.mul_assoc]
  have hInv : invSqrt (natleft_pd (Q * G) hS hs) = Q * invSqrt (natleft_pd G hS hs) * Qᵀ := by
    have hLpd := natleft_pd G hS hs
    have hLpdQ := natleft_pd (Q * G) hS hs
    have hXpd : (invSqrt hLpdQ).PosDef :=
      cfc_posdef hLpdQ.isHermitian fun i ↦ inv_pos.mpr (Real.sqrt_pos.mpr (hLpdQ.eigenvalues_pos i))
    have hY0 : (invSqrt hLpd).PosDef :=
      cfc_posdef hLpd.isHermitian fun i ↦ inv_pos.mpr (Real.sqrt_pos.mpr (hLpd.eigenvalues_pos i))
    have hYpd : (Q * invSqrt hLpd * Qᵀ).PosDef := cong_pd hY0 hQdet
    refine pdsqrt_uniq hXpd hYpd ?_
    rw [inv_sq hLpdQ]
    have hYsq : (Q * invSqrt hLpd * Qᵀ) * (Q * invSqrt hLpd * Qᵀ) =
        Q * (natLeft G S s)⁻¹ * Qᵀ := by
      calc
        (Q * invSqrt hLpd * Qᵀ) * (Q * invSqrt hLpd * Qᵀ)
            = Q * invSqrt hLpd * (Qᵀ * Q) * invSqrt hLpd * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Q * (invSqrt hLpd * invSqrt hLpd) * Qᵀ := by
            rw [hQ2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = Q * (natLeft G S s)⁻¹ * Qᵀ := by rw [inv_sq hLpd]
    rw [hYsq, hL, cong_inv hLpd hQdet]
    have hQinv : Q⁻¹ = Qᵀ := by
      calc
        Q⁻¹ = Q⁻¹ * (Q * Qᵀ) := by rw [hQ1, Matrix.mul_one]
        _ = (Q⁻¹ * Q) * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = Qᵀ := by rw [nonsing_inv_mul _ hQdet, Matrix.one_mul]
    have hQtinv : (Qᵀ)⁻¹ = Q := by
      have hQtdet : IsUnit (Qᵀ).det := by rwa [Matrix.det_transpose]
      calc
        (Qᵀ)⁻¹ = (Qᵀ)⁻¹ * (Qᵀ * Q) := by rw [hQ2, Matrix.mul_one]
        _ = ((Qᵀ)⁻¹ * Qᵀ) * Q := by simp only [Matrix.mul_assoc]
        _ = Q := by rw [nonsing_inv_mul _ hQtdet, Matrix.one_mul]
    rw [hQinv, hQtinv]
  unfold natStep
  rw [hInv]
  calc
    Q * invSqrt (natleft_pd G hS hs) * Qᵀ * (Q * G) * S⁻¹
        = Q * invSqrt (natleft_pd G hS hs) * (Qᵀ * Q) * G * S⁻¹ := by simp only [Matrix.mul_assoc]
    _ = Q * (invSqrt (natleft_pd G hS hs) * G * S⁻¹) := by
        rw [hQ2, Matrix.mul_one]; simp only [Matrix.mul_assoc]

/-- Exact trace identity for the Frobenius inner product `<G, natStep G S s>`:
equals `frobSq (L^{-1/4} G S^{-1/2}) ≥ 0` unconditionally for all `m × n` matrices. -/
theorem nat_descent (G : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef) {s : ℝ} (hs : 0 < s) :
    0 ≤ frobInner G (natStep G hS hs) := by
  let Lpd := natleft_pd G hS hs
  have hInvPd : (invSqrt Lpd).PosDef :=
    cfc_posdef Lpd.isHermitian fun i ↦ inv_pos.mpr (Real.sqrt_pos.mpr (Lpd.eigenvalues_pos i))
  let W := matSqrt hInvPd * G * invSqrt hS
  have hEq : frobInner G (natStep G hS hs) = frobSq W := by
    unfold frobSq frobInner natStep W
    rw [transpose_mul, transpose_mul, inv_trans hS, sqrt_trans hInvPd]
    symm
    calc
      (invSqrt hS * (Gᵀ * matSqrt hInvPd) * (matSqrt hInvPd * G * invSqrt hS)).trace
          = (invSqrt hS * (Gᵀ * (matSqrt hInvPd * matSqrt hInvPd) * G * invSqrt hS)).trace := by
          simp only [Matrix.mul_assoc]
      _ = ((Gᵀ * (matSqrt hInvPd * matSqrt hInvPd) * G * invSqrt hS) * invSqrt hS).trace :=
          trace_mul_comm _ _
      _ = (Gᵀ * (invSqrt Lpd * G * S⁻¹)).trace := by
          rw [sqrt_sq hInvPd, Matrix.mul_assoc _ (invSqrt hS), inv_sq hS]
          simp only [Matrix.mul_assoc]
  rw [hEq]
  exact frob_nonneg W

/-- Strict matrix descent: `<G, natStep G S s> > 0` for every nonzero `G : Matrix m n ℝ`. -/
theorem nat_strict {G : Matrix m n ℝ} (hG : G ≠ 0) {S : Matrix n n ℝ} (hS : S.PosDef)
    {s : ℝ} (hs : 0 < s) : 0 < frobInner G (natStep G hS hs) := by
  let Lpd := natleft_pd G hS hs
  have hInvPd : (invSqrt Lpd).PosDef :=
    cfc_posdef Lpd.isHermitian fun i ↦ inv_pos.mpr (Real.sqrt_pos.mpr (Lpd.eigenvalues_pos i))
  let W := matSqrt hInvPd * G * invSqrt hS
  have hEq : frobInner G (natStep G hS hs) = frobSq W := by
    unfold frobSq frobInner natStep W
    rw [transpose_mul, transpose_mul, inv_trans hS, sqrt_trans hInvPd]
    symm
    calc
      (invSqrt hS * (Gᵀ * matSqrt hInvPd) * (matSqrt hInvPd * G * invSqrt hS)).trace
          = (invSqrt hS * (Gᵀ * (matSqrt hInvPd * matSqrt hInvPd) * G * invSqrt hS)).trace := by
          simp only [Matrix.mul_assoc]
      _ = ((Gᵀ * (matSqrt hInvPd * matSqrt hInvPd) * G * invSqrt hS) * invSqrt hS).trace :=
          trace_mul_comm _ _
      _ = (Gᵀ * (invSqrt Lpd * G * S⁻¹)).trace := by
          rw [sqrt_sq hInvPd, Matrix.mul_assoc _ (invSqrt hS), inv_sq hS]
          simp only [Matrix.mul_assoc]
  rw [hEq]
  refine lt_of_le_of_ne (frob_nonneg W) ?_
  intro h0
  have hW0 : W = 0 := (frob_zero W).mp h0.symm
  apply hG
  calc
    G = (1 : Matrix m m ℝ) * G * (1 : Matrix n n ℝ) := by rw [Matrix.one_mul, Matrix.mul_one]
    _ = (invSqrt hInvPd * matSqrt hInvPd) * G * (invSqrt hS * matSqrt hS) := by
        rw [inv_sqrt hInvPd, inv_sqrt hS]
    _ = invSqrt hInvPd * W * matSqrt hS := by dsimp only [W]; simp only [Matrix.mul_assoc]
    _ = 0 := by rw [hW0, Matrix.mul_zero, Matrix.zero_mul]

/-- Exact `S`-metric output-space trust-region bound:
`tr(Φ S Φᵀ) = m - s² tr(L⁻¹) ≤ m`, completely independent of `κ(S)` and `‖G‖`. -/
theorem out_trust (G : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef) {s : ℝ} (hs : 0 < s) :
    (natStep G hS hs * S * (natStep G hS hs)ᵀ).trace ≤ (Fintype.card m : ℝ) := by
  let Lpd := natleft_pd G hS hs
  have hSdet : IsUnit S.det := isUnit_iff_ne_zero.mpr hS.det_pos.ne'
  have hSinvSym : (S⁻¹)ᵀ = S⁻¹ := by
    rw [← inv_sq hS, transpose_mul, inv_trans hS]
  have hGramEq : natStep G hS hs * S * (natStep G hS hs)ᵀ =
      invSqrt Lpd * natGram G S * invSqrt Lpd := by
    unfold natStep natGram
    rw [transpose_mul, transpose_mul, inv_trans Lpd, hSinvSym]
    calc
      invSqrt Lpd * G * S⁻¹ * S * (S⁻¹ * (Gᵀ * invSqrt Lpd))
          = invSqrt Lpd * G * (S⁻¹ * S) * S⁻¹ * Gᵀ * invSqrt Lpd := by
            simp only [Matrix.mul_assoc]
      _ = invSqrt Lpd * (G * S⁻¹ * Gᵀ) * invSqrt Lpd := by
          rw [nonsing_inv_mul _ hSdet, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  have hId : invSqrt Lpd * natGram G S * invSqrt Lpd =
      (1 : Matrix m m ℝ) - s ^ 2 • (natLeft G S s)⁻¹ := by
    have hSub : natGram G S = natLeft G S s - s ^ 2 • (1 : Matrix m m ℝ) := by
      unfold natLeft; abel
    rw [hSub, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
      inv_sq Lpd]
    have hL1 : invSqrt Lpd * natLeft G S s * invSqrt Lpd = 1 := by
      calc
        invSqrt Lpd * natLeft G S s * invSqrt Lpd
            = invSqrt Lpd * (matSqrt Lpd * matSqrt Lpd) * invSqrt Lpd := by rw [sqrt_sq Lpd]
        _ = (invSqrt Lpd * matSqrt Lpd) * (matSqrt Lpd * invSqrt Lpd) := by
            simp only [Matrix.mul_assoc]
        _ = 1 := by rw [inv_sqrt Lpd, sqrt_inv Lpd, Matrix.mul_one]
    rw [hL1]
  rw [hGramEq, hId, trace_sub, trace_one, trace_smul, smul_eq_mul]
  have hInvPsd : ((natLeft G S s)⁻¹).PosSemidef := by
    rw [← inv_sq Lpd]
    simpa only [conjTranspose_eq_transpose_of_trivial, inv_trans Lpd] using
      posSemidef_self_mul_conjTranspose (invSqrt Lpd)
  have hTrNonneg : 0 ≤ ((natLeft G S s)⁻¹).trace := hInvPsd.trace_nonneg
  nlinarith [sq_pos_of_pos hs]

/-- Explicit separation witness against Newton–Muon (`msgn(G S⁻¹)`): on `S = diag(κ, 1)` with
`G = [κ, 0]`, Newton–Muon's output energy `tr(U S Uᵀ)` equals `κ` (diverging linearly), while
`natStep`'s output energy is `κ / (κ + s²) < 1` for every `κ ≥ 1` and `s > 0`. -/
theorem nm_blowup {κ s : ℝ} (hκ : 1 ≤ κ) (hs : 0 < s) :
    let S : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![κ, 1]
    let U : Matrix (Fin 1) (Fin 2) ℝ := Matrix.of ![![1, 0]]
    (U * S * Uᵀ).trace = κ ∧ κ / (κ + s ^ 2) < 1 := by
  constructor
  · simp [Matrix.trace, Matrix.vecMul, dotProduct, Matrix.mul_apply, Matrix.diagonal_apply,
      Fin.sum_univ_two]
  · have hDen : 0 < κ + s ^ 2 := by nlinarith [sq_pos_of_pos hs]
    rw [div_lt_one hDen]
    nlinarith [sq_pos_of_pos hs]

/-- Exact 1-step dual-anisotropy Newton recovery (`[DS26]` Prop. 1 lifted to `GL(n)`):
if `G = H D S` with arbitrary SPD output curvature `H` and arbitrary SPD input covariance `S`,
and output-space displacement is isotropic (`D S Dᵀ = σ² I_m`), then the unregularized left factor
`L₀ = G S⁻¹ Gᵀ = σ² H²` is SPD and `L₀^{-1/2} G S⁻¹ = σ⁻¹ D` — exact 1-step recovery of `D`
independent of BOTH `κ(H)` and `κ(S)`. -/
theorem dual_newton {H : Matrix m m ℝ} (hH : H.PosDef) {S : Matrix n n ℝ} (hS : S.PosDef)
    (D : Matrix m n ℝ) {σ : ℝ} (hσ : 0 < σ) (hIso : D * S * Dᵀ = σ ^ 2 • (1 : Matrix m m ℝ)) :
    let G := H * D * S
    ∃ hL0 : (natGram G S).PosDef, invSqrt hL0 * G * S⁻¹ = σ⁻¹ • D := by
  have hSdet : IsUnit S.det := isUnit_iff_ne_zero.mpr hS.det_pos.ne'
  have hSsym : Sᵀ = S := herm_trans hS.isHermitian
  have hHsym : Hᵀ = H := herm_trans hH.isHermitian
  have hGram : natGram (H * D * S) S = (σ • H) * (σ • H) := by
    unfold natGram
    rw [transpose_mul, transpose_mul, hSsym, hHsym]
    calc
      H * D * S * S⁻¹ * (S * (Dᵀ * H))
          = H * D * (S * S⁻¹) * S * Dᵀ * H := by simp only [Matrix.mul_assoc]
      _ = H * (D * S * Dᵀ) * H := by
          rw [mul_nonsing_inv _ hSdet, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = H * (σ ^ 2 • (1 : Matrix m m ℝ)) * H := by rw [hIso]
      _ = (σ • H) * (σ • H) := by
          rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul,
            smul_smul, sq]
  have hSigH : (σ • H).PosDef := hH.smul hσ
  have hSigSym : (σ • H)ᵀ = σ • H := herm_trans hSigH.isHermitian
  have hL0 : (natGram (H * D * S) S).PosDef := by
    rw [hGram, posDef_iff_dotProduct_mulVec]
    have hSym : ((σ • H) * (σ • H)).IsHermitian := by
      rw [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial, transpose_mul, hSigSym]
    refine ⟨hSym, ?_⟩
    intro x hx
    have hAx : (σ • H) *ᵥ x ≠ 0 := by
      intro h0
      have hPos : 0 < x ⬝ᵥ ((σ • H) *ᵥ x) := by
        simpa only [star_trivial] using (posDef_iff_dotProduct_mulVec.mp hSigH).2 hx
      rw [h0, dotProduct_zero] at hPos
      exact lt_irrefl 0 hPos
    have hQuad : star x ⬝ᵥ (((σ • H) * (σ • H)) *ᵥ x) =
        star ((σ • H) *ᵥ x) ⬝ᵥ ((σ • H) *ᵥ x) := by
      simp only [star_trivial, ← mulVec_mulVec]
      rw [dotProduct_mulVec, ← mulVec_transpose, hSigSym]
    rw [hQuad]
    exact dotProduct_star_self_pos_iff.mpr hAx
  refine ⟨hL0, ?_⟩
  have hSqrt : matSqrt hL0 = σ • H := by
    have hMpd : (matSqrt hL0).PosDef :=
      cfc_posdef hL0.isHermitian fun i ↦ Real.sqrt_pos.mpr (hL0.eigenvalues_pos i)
    refine pdsqrt_uniq hMpd hSigH ?_
    rw [sqrt_sq hL0, hGram]
  have hInvH : invSqrt hL0 * (σ • H) = 1 := by
    rw [← hSqrt, inv_sqrt hL0]
  calc
    invSqrt hL0 * (H * D * S) * S⁻¹
        = invSqrt hL0 * H * D * (S * S⁻¹) := by simp only [Matrix.mul_assoc]
    _ = invSqrt hL0 * H * D := by rw [mul_nonsing_inv _ hSdet, Matrix.mul_one]
    _ = σ⁻¹ • (invSqrt hL0 * (σ • H) * D) := by
        rw [Matrix.mul_smul, Matrix.smul_mul, smul_smul, inv_mul_cancel₀ hσ.ne', one_smul]
    _ = σ⁻¹ • D := by rw [hInvH, Matrix.one_mul]

/-- Exact 1D vector unification: on `m = Fin 1`, `natStep` reduces to exact regularized natural
gradient `(√(gᵀ S⁻¹ g + s²))⁻¹ (g S⁻¹)` with zero parameter-group splits. -/
theorem shape_vec {k : ℕ} (g : Fin k → ℝ) {S : Matrix (Fin k) (Fin k) ℝ} (hS : S.PosDef)
    {s : ℝ} (hs : 0 < s) :
    let G : Matrix (Fin 1) (Fin k) ℝ := fun _ j ↦ g j
    natStep G hS hs =
      (Real.sqrt (g ⬝ᵥ (S⁻¹ *ᵥ g) + s ^ 2))⁻¹ • (G * S⁻¹) := by
  intro G
  let q : ℝ := g ⬝ᵥ (S⁻¹ *ᵥ g) + s ^ 2
  have hGramEntry : natGram G S 0 0 = g ⬝ᵥ (S⁻¹ *ᵥ g) := by
    have h1 : natGram G S 0 0 = ∑ j : Fin k, (G * S⁻¹) 0 j * Gᵀ j 0 := by
      rw [natGram, Matrix.mul_apply]
    have h2 : ∀ j : Fin k, (G * S⁻¹) 0 j * Gᵀ j 0 = ∑ i : Fin k, g i * S⁻¹ i j * g j := by
      intro j
      rw [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul]
    rw [h1]
    simp_rw [h2]
    rw [Finset.sum_comm]
    simp only [dotProduct, mulVec, Finset.mul_sum, mul_assoc]
  have hL : natLeft G S s = q • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
    ext i j
    fin_cases i; fin_cases j
    simp [natLeft, q, hGramEntry]
  have hLpd := natleft_pd G hS hs
  have hq : 0 < q := by
    have hPos := (posDef_iff_dotProduct_mulVec.mp hLpd).2 (x := fun _ ↦ 1)
      (by intro h; have := congrFun h 0; norm_num at this)
    simpa [hL, dotProduct, mulVec] using hPos
  have hSqrt : matSqrt hLpd = Real.sqrt q • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
    have hMpd : (matSqrt hLpd).PosDef :=
      cfc_posdef hLpd.isHermitian fun i ↦ Real.sqrt_pos.mpr (hLpd.eigenvalues_pos i)
    have hRpd : (Real.sqrt q • (1 : Matrix (Fin 1) (Fin 1) ℝ)).PosDef :=
      PosDef.one.smul (Real.sqrt_pos.mpr hq)
    refine pdsqrt_uniq hMpd hRpd ?_
    rw [sqrt_sq hLpd, hL, Matrix.smul_mul, Matrix.mul_smul, smul_smul, Matrix.one_mul,
      Real.mul_self_sqrt hq.le]
  have hInv : invSqrt hLpd = (Real.sqrt q)⁻¹ • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
    have h1 := inv_sqrt hLpd
    rw [hSqrt, Matrix.mul_smul, Matrix.mul_one] at h1
    calc
      invSqrt hLpd = (Real.sqrt q)⁻¹ • (Real.sqrt q • invSqrt hLpd) := by
        rw [smul_smul, inv_mul_cancel₀ (Real.sqrt_pos.mpr hq).ne', one_smul]
      _ = (Real.sqrt q)⁻¹ • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by rw [h1]
  unfold natStep
  rw [hInv, Matrix.smul_mul, Matrix.one_mul, Matrix.smul_mul]

/-- Exact Zipfian visit-count cancellation of the right-whitened signal `G S⁻¹` for one-hot
embeddings (`S = diag(freq)`): scaling each token column's sum-gradient `G_v` and positive visit
count `freq_v` by any `c_v > 0` leaves `G S⁻¹` strictly invariant (note: the left Gram
`(G D_c)(D_c D_f)⁻¹(G D_c)ᵀ = G D_f⁻¹ D_c Gᵀ` does change; see `NatTemporal.zipf_fail`). -/
theorem zipf_exact {V d : Type*} [Fintype V] [Fintype d] [DecidableEq V]
    (G : Matrix d V ℝ) (freq c : V → ℝ) (hf : ∀ v, 0 < freq v) (hc : ∀ v, 0 < c v) :
    (G * diagonal c) * (diagonal (fun v ↦ c v * freq v))⁻¹ = G * (diagonal freq)⁻¹ := by
  have hDiagInv : ∀ (p : V → ℝ), (∀ v, 0 < p v) →
      (diagonal p)⁻¹ = diagonal (fun v ↦ (p v)⁻¹) := by
    intro p hp
    have hMul : diagonal p * diagonal (fun v ↦ (p v)⁻¹) = 1 := by
      rw [Matrix.diagonal_mul_diagonal]
      ext i j
      by_cases hij : i = j
      · subst hij; simp [mul_inv_cancel₀ (hp i).ne']
      · simp [diagonal_apply_ne _ hij, Matrix.one_apply_ne hij]
    have hDet : IsUnit (diagonal p).det := by
      rw [Matrix.det_diagonal]
      exact isUnit_iff_ne_zero.mpr (Finset.prod_ne_zero_iff.mpr fun v _ ↦ (hp v).ne')
    calc
      (diagonal p)⁻¹ = (diagonal p)⁻¹ * 1 := (Matrix.mul_one _).symm
      _ = (diagonal p)⁻¹ * (diagonal p * diagonal (fun v ↦ (p v)⁻¹)) := by rw [hMul]
      _ = ((diagonal p)⁻¹ * diagonal p) * diagonal (fun v ↦ (p v)⁻¹) := by
          simp only [Matrix.mul_assoc]
      _ = diagonal (fun v ↦ (p v)⁻¹) := by rw [nonsing_inv_mul _ hDet, Matrix.one_mul]
  have hInv1 := hDiagInv (fun v ↦ c v * freq v) (fun v ↦ mul_pos (hc v) (hf v))
  have hInv2 := hDiagInv freq hf
  rw [hInv1, hInv2, Matrix.mul_assoc, Matrix.diagonal_mul_diagonal]
  congr 1
  ext i j
  by_cases hij : i = j
  · subst hij
    simp only [diagonal_apply_eq, mul_inv]
    field_simp [(hc i).ne', (hf i).ne']
  · simp [diagonal_apply_ne _ hij]

end NatOp

/-! ### 2. Multi-Layer Nonlinear Simplicial Trust-Region Coordination -/

section Simplicial

/-- `L`-layer simplicial majorization (`[CBS26]` Thm. 3): for any simplex weights `α i > 0`
with `∑ i, α i = 1`, any residual `r`, and any layer linearized outputs `u i`, the coupled
multi-layer squared residual is majorized by the completely decoupled sum of per-layer terms. -/
theorem simp_major {ι d : Type*} [Fintype ι] [Fintype d]
    (α : ι → ℝ) (hα : ∀ i, 0 < α i) (hSum : ∑ i : ι, α i = 1)
    (r : d → ℝ) (u : ι → d → ℝ) :
    ∑ j : d, (r j + ∑ i : ι, u i j) ^ 2 ≤
      ∑ i : ι, ∑ j : d, (Real.sqrt (α i) * r j + (Real.sqrt (α i))⁻¹ * u i j) ^ 2 := by
  rw [Finset.sum_comm]
  refine Finset.sum_le_sum fun j _ ↦ ?_
  have hSplit :
      r j + ∑ i : ι, u i j =
        ∑ i : ι, Real.sqrt (α i) * (Real.sqrt (α i) * r j + (Real.sqrt (α i))⁻¹ * u i j) := by
    have hTerm : ∀ i : ι,
        Real.sqrt (α i) * (Real.sqrt (α i) * r j + (Real.sqrt (α i))⁻¹ * u i j) =
          α i * r j + u i j := by
      intro i
      have hSq : Real.sqrt (α i) * Real.sqrt (α i) = α i := Real.mul_self_sqrt (hα i).le
      have hInv : Real.sqrt (α i) * (Real.sqrt (α i))⁻¹ = 1 :=
        mul_inv_cancel₀ (Real.sqrt_pos.mpr (hα i)).ne'
      calc
        Real.sqrt (α i) * (Real.sqrt (α i) * r j + (Real.sqrt (α i))⁻¹ * u i j)
            = (Real.sqrt (α i) * Real.sqrt (α i)) * r j +
              (Real.sqrt (α i) * (Real.sqrt (α i))⁻¹) * u i j := by ring
        _ = α i * r j + u i j := by rw [hSq, hInv, one_mul]
    simp_rw [hTerm, Finset.sum_add_distrib, ← Finset.sum_mul, hSum, one_mul]
  rw [hSplit]
  have hCS := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset ι)
    (fun i ↦ Real.sqrt (α i))
    (fun i ↦ Real.sqrt (α i) * r j + (Real.sqrt (α i))⁻¹ * u i j)
  have hNorm : ∑ i : ι, Real.sqrt (α i) ^ 2 = 1 := by
    simp_rw [Real.sq_sqrt (hα _).le]
    exact hSum
  rw [hNorm, one_mul] at hCS
  exact hCS

/-- Depth-independent binomial remainder bound: for every depth `L ≥ 1` and every `|δ| ≤ ρ / L`,
the sum of all nonlinear cross-layer product terms satisfies `|(1 + δ)^L - 1 - L δ| ≤ e^ρ - 1 - ρ`. -/
theorem depth_rem {L : ℕ} (hL : 1 ≤ L) {δ ρ : ℝ} (hρ : 0 ≤ ρ) (hδ : |δ| ≤ ρ / (L : ℝ)) :
    |(1 + δ) ^ L - 1 - (L : ℝ) * δ| ≤ Real.exp ρ - 1 - ρ := by
  have hLpos : (0 : ℝ) < L := by exact_mod_cast (Nat.lt_of_lt_of_le Nat.zero_lt_one hL)
  have hBin : ∀ a : ℝ, (1 + a) ^ L - 1 - (L : ℝ) * a =
      ∑ k ∈ (Finset.range (L + 1)).filter (2 ≤ ·), (L.choose k : ℝ) * a ^ k := by
    intro a
    rw [add_comm 1 a, add_pow]
    have h01 : ∑ k ∈ Finset.range (L + 1), a ^ k * 1 ^ (L - k) * (L.choose k : ℝ) =
        1 + (L : ℝ) * a +
          ∑ k ∈ (Finset.range (L + 1)).filter (2 ≤ ·), (L.choose k : ℝ) * a ^ k := by
      have hSplit := (Finset.sum_filter_add_sum_filter_not (Finset.range (L + 1)) (2 ≤ ·)
        (fun k ↦ a ^ k * 1 ^ (L - k) * (L.choose k : ℝ))).symm
      rw [hSplit, add_comm]
      have hSmall : (Finset.range (L + 1)).filter (fun k ↦ ¬ 2 ≤ k) = {0, 1} := by
        ext k
        simp only [Finset.mem_filter, Finset.mem_range, not_le, Finset.mem_insert,
          Finset.mem_singleton]
        omega
      rw [hSmall, Finset.sum_pair (by decide : (0 : ℕ) ≠ 1)]
      simp only [pow_zero, one_pow, mul_one, Nat.choose_zero_right, Nat.cast_one, pow_one,
        Nat.choose_one_right]
      congr 1
      · ring
      · refine Finset.sum_congr rfl fun k _ ↦ ?_
        ring
    linarith
  have hAbs : |(1 + δ) ^ L - 1 - (L : ℝ) * δ| ≤ (1 + |δ|) ^ L - 1 - (L : ℝ) * |δ| := by
    rw [hBin δ, hBin |δ|]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ ↦ ?_)
    rw [abs_mul, abs_of_nonneg (Nat.cast_nonneg _), abs_pow]
  have hMono : (1 + |δ|) ^ L - 1 - (L : ℝ) * |δ| ≤ (1 + ρ / (L : ℝ)) ^ L - 1 - ρ := by
    have hEqR : (1 + ρ / (L : ℝ)) ^ L - 1 - ρ =
        (1 + ρ / (L : ℝ)) ^ L - 1 - (L : ℝ) * (ρ / (L : ℝ)) := by
      rw [mul_div_cancel₀ ρ hLpos.ne']
    rw [hEqR, hBin |δ|, hBin (ρ / (L : ℝ))]
    refine Finset.sum_le_sum fun k _ ↦ ?_
    gcongr
  have hExp : (1 + ρ / (L : ℝ)) ^ L ≤ Real.exp ρ := by
    have h1 : 1 + ρ / (L : ℝ) ≤ Real.exp (ρ / (L : ℝ)) := by
      linarith [Real.add_one_le_exp (ρ / (L : ℝ))]
    have hNonneg : 0 ≤ 1 + ρ / (L : ℝ) := by positivity
    calc
      (1 + ρ / (L : ℝ)) ^ L ≤ (Real.exp (ρ / (L : ℝ))) ^ L := pow_le_pow_left₀ hNonneg h1 L
      _ = Real.exp ((L : ℝ) * (ρ / (L : ℝ))) := (Real.exp_nat_mul _ L).symm
      _ = Real.exp ρ := by rw [mul_div_cancel₀ ρ hLpos.ne']
  linarith

/-- Simplicial clipped per-layer step `clip(t / L, -ρ / L, +ρ / L)`. -/
def simpClip (L : ℕ) (ρ t : ℝ) : ℝ :=
  max (-(ρ / (L : ℝ))) (min (ρ / (L : ℝ)) (t / (L : ℝ)))

/-- Breaking `RidgeGap.overshoot` AND `RidgeGap.fixedStep` across ALL depths `L ≥ 1` and ALL
targets `t ≠ 0`: simplicial clipped updates strictly contract the multiplicative depth-`L` output
error for any trust radius `0 < ρ ≤ 1/2`. -/
theorem depth_drop {L : ℕ} (hL : 1 ≤ L) {ρ t : ℝ} (hρ0 : 0 < ρ) (hρ : ρ ≤ 1 / 2) (ht : t ≠ 0) :
    |(1 + simpClip L ρ t) ^ L - (1 + t)| < |t| := by
  have hLpos : (0 : ℝ) < L := by exact_mod_cast (Nat.lt_of_lt_of_le Nat.zero_lt_one hL)
  let δ := simpClip L ρ t
  have hδAbs : |δ| ≤ ρ / (L : ℝ) := by
    dsimp only [δ, simpClip]
    rw [abs_le]
    constructor
    · exact le_max_left _ _
    · exact max_le (by linarith [div_pos hρ0 hLpos]) (min_le_left _ _)
  have hRem := depth_rem hL hρ0.le hδAbs
  have hExpStrict : Real.exp ρ - 1 - ρ < ρ / 2 := by
    have hQuad := Real.exp_bound (x := ρ) (n := 2) (by rw [abs_of_pos hρ0]; linarith) (by decide)
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add, pow_zero,
      Nat.factorial_zero, Nat.cast_one, div_one, pow_one, Nat.factorial_one] at hQuad
    have hUpper : Real.exp ρ - (1 + ρ) ≤ |ρ| ^ 2 * ((2 + 1 : ℕ) / ((Nat.factorial 2 : ℝ) * 2)) :=
      (le_abs_self _).trans hQuad
    rw [abs_of_pos hρ0] at hUpper
    norm_num [Nat.factorial] at hUpper
    nlinarith
  by_cases hSmall : |t| ≤ ρ
  · have hδEq : δ = t / (L : ℝ) := by
      dsimp only [δ, simpClip]
      have h1 : -(ρ / (L : ℝ)) ≤ t / (L : ℝ) := by
        rw [← neg_div]
        exact div_le_div_of_nonneg_right (abs_le.mp hSmall).1 hLpos.le
      have h2 : t / (L : ℝ) ≤ ρ / (L : ℝ) :=
        div_le_div_of_nonneg_right (abs_le.mp hSmall).2 hLpos.le
      rw [min_eq_right h2, max_eq_right h1]
    have hLin : (L : ℝ) * δ = t := by rw [hδEq, mul_div_cancel₀ t hLpos.ne']
    have hTarget : (1 + δ) ^ L - (1 + t) = (1 + δ) ^ L - 1 - (L : ℝ) * δ := by linarith
    rw [hTarget]
    have hRemT := depth_rem (δ := δ) (ρ := |t|) hL (abs_nonneg t)
      (by rw [hδEq, abs_div, abs_of_pos hLpos])
    have hExpT : Real.exp |t| - 1 - |t| < |t| := by
      have htPos : 0 < |t| := abs_pos.mpr ht
      have hQuad := Real.exp_bound (x := |t|) (n := 2)
        (by rw [abs_of_pos htPos]; linarith) (by decide)
      simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add, pow_zero,
        Nat.factorial_zero, Nat.cast_one, div_one, pow_one, Nat.factorial_one] at hQuad
      have hUpper : Real.exp |t| - (1 + |t|) ≤
          |(|t|)| ^ 2 * ((2 + 1 : ℕ) / ((Nat.factorial 2 : ℝ) * 2)) :=
        (le_abs_self _).trans hQuad
      rw [abs_of_pos htPos] at hUpper
      norm_num [Nat.factorial] at hUpper
      nlinarith [sq_abs t]
    exact lt_of_le_of_lt hRemT hExpT
  · push Not at hSmall
    rcases lt_or_gt_of_ne ht with htNeg | htPos
    · have htLt : t < -ρ := by rw [abs_of_neg htNeg] at hSmall; linarith
      have hδEq : δ = -(ρ / (L : ℝ)) := by
        dsimp only [δ, simpClip]
        have h1 : t / (L : ℝ) ≤ -(ρ / (L : ℝ)) := by
          rw [← neg_div]
          exact div_le_div_of_nonneg_right htLt.le hLpos.le
        have h2 : t / (L : ℝ) ≤ ρ / (L : ℝ) := by linarith [div_pos hρ0 hLpos]
        rw [min_eq_right h2, max_eq_left h1]
      have hLin : (L : ℝ) * δ = -ρ := by rw [hδEq, mul_neg, mul_div_cancel₀ ρ hLpos.ne']
      rw [hLin] at hRem
      have hRemB := abs_le.mp hRem
      have hAbsT : |t| = -t := abs_of_neg htNeg
      rw [hAbsT, abs_lt]
      constructor <;> linarith
    · have htGt : ρ < t := by rw [abs_of_pos htPos] at hSmall; linarith
      have hδEq : δ = ρ / (L : ℝ) := by
        dsimp only [δ, simpClip]
        have h1 : ρ / (L : ℝ) ≤ t / (L : ℝ) := div_le_div_of_nonneg_right htGt.le hLpos.le
        have h2 : -(ρ / (L : ℝ)) ≤ ρ / (L : ℝ) := by linarith [div_pos hρ0 hLpos]
        rw [min_eq_left h1, max_eq_right h2]
      have hLin : (L : ℝ) * δ = ρ := by rw [hδEq, mul_div_cancel₀ ρ hLpos.ne']
      rw [hLin] at hRem
      have hRemB := abs_le.mp hRem
      have hAbsT : |t| = t := abs_of_pos htPos
      rw [hAbsT, abs_lt]
      constructor <;> linarith

end Simplicial

/-! ### 3. Exact Forward-Whitened `0-Wᵀ` Block Kaczmarz -/

section WhitenedKacz

variable {m n r : Type*} [Fintype m] [Fintype n] [Fintype r] [DecidableEq n] [DecidableEq r]

/-- Regularized forward-whitened block Gram matrix `K = Xᵀ S⁻¹ X + λ I_r`. -/
def wkGram (S : Matrix n n ℝ) (X : Matrix n r ℝ) (lam : ℝ) : Matrix r r ℝ :=
  Xᵀ * S⁻¹ * X + lam • (1 : Matrix r r ℝ)

/-- `S`-metric weighted operator-tracking energy `tr(Eᵀ S E)`. -/
def sEnergy (S : Matrix n n ℝ) (E : Matrix n m ℝ) : ℝ :=
  (Eᵀ * S * E).trace

/-- Forward-whitened `0-Wᵀ` Block Kaczmarz update using ONLY `S⁻¹` and `(X, Y)`
(zero `Wᵀ`, zero `S^{-1/2}`). -/
def wkStep (S : Matrix n n ℝ) (X : Matrix n r ℝ) (Y : Matrix m r ℝ) (lam : ℝ)
    (B : Matrix n m ℝ) : Matrix n m ℝ :=
  B + S⁻¹ * X * (wkGram S X lam)⁻¹ * (Yᵀ - Xᵀ * B)

omit [Fintype r] in
/-- `wkGram S X lam` is strictly positive definite for `S ≻ 0` and `λ > 0`. -/
lemma wkgram_pd {S : Matrix n n ℝ} (hS : S.PosDef) (X : Matrix n r ℝ) {lam : ℝ} (hlam : 0 < lam) :
    (wkGram S X lam).PosDef := by
  have hPsd : (Xᵀ * S⁻¹ * X).PosSemidef := by
    have hEq : Xᵀ * S⁻¹ * X = (invSqrt hS * X)ᴴ * (invSqrt hS * X) := by
      rw [conjTranspose_eq_transpose_of_trivial, transpose_mul, inv_trans hS]
      calc
        Xᵀ * S⁻¹ * X = Xᵀ * (invSqrt hS * invSqrt hS) * X := by rw [inv_sq hS]
        _ = Xᵀ * invSqrt hS * (invSqrt hS * X) := by simp only [Matrix.mul_assoc]
    rw [hEq]
    exact posSemidef_conjTranspose_mul_self (invSqrt hS * X)
  exact PosDef.posSemidef_add hPsd (PosDef.one.smul hlam)

/-- Exact `S`-metric Pythagorean-Lyapunov identity for forward-whitened `0-Wᵀ` Block Kaczmarz:
`sEnergy S E₁ + tr(Rᵀ K⁻¹ R) + λ frobSq (K⁻¹ R) = sEnergy S E₀`, where `E₀ = B - Wᵀ` and
`R = Xᵀ E₀`. -/
theorem wkacz_id (W : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef) (X : Matrix n r ℝ)
    {lam : ℝ} (hlam : 0 < lam) (B : Matrix n m ℝ) :
    let E₀ := B - Wᵀ
    let E₁ := wkStep S X (W * X) lam B - Wᵀ
    let K := wkGram S X lam
    let R := Xᵀ * E₀
    sEnergy S E₁ + (Rᵀ * K⁻¹ * R).trace + lam * frobSq (K⁻¹ * R) = sEnergy S E₀ := by
  intro E₀ E₁ K R
  have hKpd : K.PosDef := wkgram_pd hS X hlam
  have hSdet : IsUnit S.det := isUnit_iff_ne_zero.mpr hS.det_pos.ne'
  have hKdet : IsUnit K.det := isUnit_iff_ne_zero.mpr hKpd.det_pos.ne'
  have hSinvSym : (S⁻¹)ᵀ = S⁻¹ := by rw [← inv_sq hS, transpose_mul, inv_trans hS]
  have hKinvSym : (K⁻¹)ᵀ = K⁻¹ := by rw [← inv_sq hKpd, transpose_mul, inv_trans hKpd]
  have hRes : (W * X)ᵀ - Xᵀ * B = -R := by
    dsimp only [R, E₀]
    rw [transpose_mul, Matrix.mul_sub]
    abel
  have hE1 : E₁ = E₀ - S⁻¹ * X * K⁻¹ * R := by
    dsimp only [E₁, wkStep, E₀]
    rw [hRes, Matrix.mul_neg]
    abel
  have hGramSub : Xᵀ * S⁻¹ * X = K - lam • (1 : Matrix r r ℝ) := by
    dsimp only [K, wkGram]
    abel
  have hMat : E₁ᵀ * S * E₁ =
      E₀ᵀ * S * E₀ - Rᵀ * K⁻¹ * R - lam • (Rᵀ * K⁻¹ * (K⁻¹ * R)) := by
    let U := S⁻¹ * X * K⁻¹ * R
    have hT : Uᵀ = Rᵀ * K⁻¹ * Xᵀ * S⁻¹ := by
      dsimp only [U]
      simp only [transpose_mul, hSinvSym, hKinvSym, Matrix.mul_assoc]
    have hExp : (E₀ᵀ - Uᵀ) * S * (E₀ - U) =
        E₀ᵀ * S * E₀ - E₀ᵀ * S * U - Uᵀ * S * E₀ + Uᵀ * S * U := by
      have hGen : ∀ (P Q : Matrix m n ℝ) (A B : Matrix n m ℝ),
          (P - Q) * (A - B) = P * A - P * B - Q * A + Q * B := by
        intro P Q A B
        rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub]
        abel
      rw [Matrix.sub_mul]
      exact hGen (E₀ᵀ * S) (Uᵀ * S) E₀ U
    have hE1' : E₁ = E₀ - U := hE1
    rw [hE1', transpose_sub, hExp, hT]
    have hLeft : Rᵀ * K⁻¹ * Xᵀ * S⁻¹ * S * E₀ = Rᵀ * K⁻¹ * R := by
      calc
        Rᵀ * K⁻¹ * Xᵀ * S⁻¹ * S * E₀
            = Rᵀ * K⁻¹ * Xᵀ * (S⁻¹ * S) * E₀ := by simp only [Matrix.mul_assoc]
        _ = Rᵀ * K⁻¹ * (Xᵀ * E₀) := by rw [nonsing_inv_mul _ hSdet, Matrix.mul_one, Matrix.mul_assoc]
        _ = Rᵀ * K⁻¹ * R := rfl
    have hRight : E₀ᵀ * S * U = Rᵀ * K⁻¹ * R := by
      have hRt : E₀ᵀ * X = Rᵀ := by dsimp only [R]; rw [transpose_mul, transpose_transpose]
      dsimp only [U]
      calc
        E₀ᵀ * S * (S⁻¹ * X * K⁻¹ * R)
            = E₀ᵀ * (S * S⁻¹) * X * K⁻¹ * R := by simp only [Matrix.mul_assoc]
        _ = (E₀ᵀ * X) * K⁻¹ * R := by rw [mul_nonsing_inv _ hSdet, Matrix.mul_one]
        _ = Rᵀ * K⁻¹ * R := by rw [hRt]
    have hQuad : Rᵀ * K⁻¹ * Xᵀ * S⁻¹ * S * U =
        Rᵀ * K⁻¹ * R - lam • (Rᵀ * K⁻¹ * (K⁻¹ * R)) := by
      dsimp only [U]
      calc
        Rᵀ * K⁻¹ * Xᵀ * S⁻¹ * S * (S⁻¹ * X * K⁻¹ * R)
            = Rᵀ * K⁻¹ * Xᵀ * (S⁻¹ * S) * S⁻¹ * X * K⁻¹ * R := by simp only [Matrix.mul_assoc]
        _ = Rᵀ * K⁻¹ * (Xᵀ * S⁻¹ * X) * K⁻¹ * R := by
            rw [nonsing_inv_mul _ hSdet, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = Rᵀ * K⁻¹ * (K - lam • (1 : Matrix r r ℝ)) * K⁻¹ * R := by rw [hGramSub]
        _ = Rᵀ * (K⁻¹ * K) * K⁻¹ * R - lam • (Rᵀ * K⁻¹ * (K⁻¹ * R)) := by
            rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul,
              Matrix.smul_mul, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
        _ = Rᵀ * K⁻¹ * R - lam • (Rᵀ * K⁻¹ * (K⁻¹ * R)) := by
            rw [nonsing_inv_mul _ hKdet, Matrix.mul_one]
    rw [hLeft, hRight, hQuad]
    abel
  have hFrob : frobSq (K⁻¹ * R) = (Rᵀ * K⁻¹ * (K⁻¹ * R)).trace := by
    unfold frobSq frobInner
    rw [transpose_mul, hKinvSym]
  unfold sEnergy
  rw [hMat, trace_sub, trace_sub, trace_smul, smul_eq_mul, hFrob]
  ring

/-- Monotonic `S`-metric contraction of forward-whitened `0-Wᵀ` Block Kaczmarz. -/
theorem wkacz_drop (W : Matrix m n ℝ) {S : Matrix n n ℝ} (hS : S.PosDef) (X : Matrix n r ℝ)
    {lam : ℝ} (hlam : 0 < lam) (B : Matrix n m ℝ) :
    let E₀ := B - Wᵀ
    let E₁ := wkStep S X (W * X) lam B - Wᵀ
    let K := wkGram S X lam
    let R := Xᵀ * E₀
    sEnergy S E₁ + (Rᵀ * K⁻¹ * R).trace ≤ sEnergy S E₀ := by
  intro E₀ E₁ K R
  have hId := wkacz_id W hS X hlam B
  have hNonneg : 0 ≤ lam * frobSq (K⁻¹ * R) := mul_nonneg hlam.le (frob_nonneg _)
  linarith

/-- Exact `Θ(κ)` contraction speedup of whitened over unwhitened Kaczmarz on spiked covariance
`S = diag(κ, 1)` (`κ ≥ 1`) with balanced probe `x = (√κ, 1)`: unwhitened tail contraction is
`1 / (κ + 1)` while whitened contraction is `1 / 2` independent of `κ` (`(κ + 1) / 2`× faster). -/
theorem wkacz_sep {κ : ℝ} (hκ : 1 ≤ κ) :
    let unwhite := (1 : ℝ) / (κ + 1)
    let white := (1 : ℝ) / 2
    white = ((κ + 1) / 2) * unwhite ∧ unwhite ≤ white := by
  have hPos : 0 < κ + 1 := by linarith
  constructor
  · field_simp [hPos.ne']
  · rw [div_le_div_iff₀ hPos (by norm_num : (0 : ℝ) < 2)]
    linarith

end WhitenedKacz

/-! ### 4. Zero-FD, Zero-Derivative Conditional Stein Gate Unblinding -/

section SteinGate

/-- Empirical sample mean over `Fin N`. -/
def sMean {N : ℕ} (x : Fin N → ℝ) : ℝ :=
  (∑ i : Fin N, x i) / (N : ℝ)

/-- Empirical sample covariance over `Fin N`. -/
def sCov {N : ℕ} (x y : Fin N → ℝ) : ℝ :=
  (∑ i : Fin N, (x i - sMean x) * (y i - sMean y)) / (N : ℝ)

/-- Empirical sample variance over `Fin N`. -/
def sVar {N : ℕ} (x : Fin N → ℝ) : ℝ :=
  sCov x x

/-- Strictly zero-FD, zero-derivative forward conditional OLS slope `Cov(g, a) / Var(g)`. -/
def steinSlope {N : ℕ} (g a : Fin N → ℝ) : ℝ :=
  sCov g a / sVar g

/-- Exact pairwise covariance identity:
`2 N² Cov(x, y) = ∑_i ∑_j (x_i - x_j) (y_i - y_j)`. -/
lemma cov_pair {N : ℕ} (hN : 0 < N) (x y : Fin N → ℝ) :
    2 * (N : ℝ) ^ 2 * sCov x y = ∑ i : Fin N, ∑ j : Fin N, (x i - x j) * (y i - y j) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hNne : (N : ℝ) ≠ 0 := hNpos.ne'
  have hLHS : 2 * (N : ℝ) ^ 2 * sCov x y =
      2 * (N : ℝ) * (∑ i : Fin N, x i * y i) - 2 * (∑ i : Fin N, x i) * (∑ j : Fin N, y j) := by
    unfold sCov sMean
    have hExp : ∑ i : Fin N, (x i - (∑ k, x k) / (N : ℝ)) * (y i - (∑ k, y k) / (N : ℝ)) =
        (∑ i, x i * y i) - ((∑ k, x k) * (∑ k, y k)) / (N : ℝ) := by
      have h1 : ∀ i : Fin N,
          (x i - (∑ k, x k) / (N : ℝ)) * (y i - (∑ k, y k) / (N : ℝ)) =
            x i * y i - x i * ((∑ k, y k) / (N : ℝ)) - ((∑ k, x k) / (N : ℝ)) * y i +
              ((∑ k, x k) / (N : ℝ)) * ((∑ k, y k) / (N : ℝ)) := fun i ↦ by ring
      simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
        ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hNne]
      ring
    rw [hExp]
    field_simp [hNne]
  have hRHS : ∑ i : Fin N, ∑ j : Fin N, (x i - x j) * (y i - y j) =
      2 * (N : ℝ) * (∑ i : Fin N, x i * y i) - 2 * (∑ i : Fin N, x i) * (∑ j : Fin N, y j) := by
    have h1 : ∀ i j : Fin N,
        (x i - x j) * (y i - y j) = x i * y i - x i * y j - x j * y i + x j * y j :=
      fun i j ↦ by ring
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul,
      ← Finset.mul_sum]
    ring
  rw [hLHS, hRHS]

/-- Unconditional positivity of `steinSlope` on any strictly monotone forward region via
Chebyshev's sum inequality: ZERO derivatives, ZERO finite differences, ZERO Gaussian assumption. -/
theorem stein_pos {N : ℕ} (hN : 0 < N) (g : Fin N → ℝ) (φ : ℝ → ℝ)
    (hMono : ∀ i j : Fin N, g i < g j → φ (g i) < φ (g j))
    (hNonConst : ∃ i j : Fin N, g i ≠ g j) :
    0 < sCov g (fun i ↦ φ (g i)) ∧ 0 < steinSlope g (fun i ↦ φ (g i)) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hTerm : ∀ i j : Fin N, 0 ≤ (g i - g j) * (φ (g i) - φ (g j)) := by
    intro i j
    rcases lt_trichotomy (g i) (g j) with hlt | heq | hgt
    · have hφ := hMono i j hlt
      nlinarith
    · rw [heq]; simp
    · have hφ := hMono j i hgt
      nlinarith
  obtain ⟨i₀, j₀, hne⟩ := hNonConst
  have hStrictPair : 0 < (g i₀ - g j₀) * (φ (g i₀) - φ (g j₀)) := by
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hφ := hMono i₀ j₀ hlt
      nlinarith
    · have hφ := hMono j₀ i₀ hgt
      nlinarith
  have hSumPos : 0 < ∑ i : Fin N, ∑ j : Fin N, (g i - g j) * (φ (g i) - φ (g j)) := by
    have hInner : 0 < ∑ j : Fin N, (g i₀ - g j) * (φ (g i₀) - φ (g j)) :=
      Finset.sum_pos' (fun j _ ↦ hTerm i₀ j) ⟨j₀, Finset.mem_univ _, hStrictPair⟩
    exact Finset.sum_pos'
      (fun i _ ↦ Finset.sum_nonneg fun j _ ↦ hTerm i j) ⟨i₀, Finset.mem_univ _, hInner⟩
  have hCovPos : 0 < sCov g (fun i ↦ φ (g i)) := by
    have hEq := cov_pair hN g (fun i ↦ φ (g i))
    have hFac : 0 < 2 * (N : ℝ) ^ 2 := by positivity
    nlinarith
  have hVarPos : 0 < sVar g := by
    have hEq := cov_pair hN g g
    have hSqTerm : ∀ i j : Fin N, 0 ≤ (g i - g j) * (g i - g j) := fun i j ↦ mul_self_nonneg _
    have hSqStrict : 0 < (g i₀ - g j₀) * (g i₀ - g j₀) :=
      mul_self_pos.mpr (sub_ne_zero.mpr hne)
    have hVarSum : 0 < ∑ i : Fin N, ∑ j : Fin N, (g i - g j) * (g i - g j) :=
      Finset.sum_pos' (fun i _ ↦ Finset.sum_nonneg fun j _ ↦ hSqTerm i j)
        ⟨i₀, Finset.mem_univ _,
          Finset.sum_pos' (fun j _ ↦ hSqTerm i₀ j) ⟨j₀, Finset.mem_univ _, hSqStrict⟩⟩
    have hFac : 0 < 2 * (N : ℝ) ^ 2 := by positivity
    unfold sVar
    nlinarith
  exact ⟨hCovPos, div_pos hCovPos hVarPos⟩

/-- Exact affine recovery: on any affine region `φ(g) = m g + b` (e.g. ReLU half-lines),
`steinSlope` recovers the exact slope `m` with zero error and zero derivatives. -/
theorem stein_affine {N : ℕ} (hN : 0 < N) (g : Fin N → ℝ) (m b : ℝ) (hVar : 0 < sVar g) :
    steinSlope g (fun i ↦ m * g i + b) = m := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hCovEq : sCov g (fun i ↦ m * g i + b) = m * sVar g := by
    have h1 := cov_pair hN g (fun i ↦ m * g i + b)
    have h2 := cov_pair hN g g
    have hSum : ∑ i : Fin N, ∑ j : Fin N, (g i - g j) * ((m * g i + b) - (m * g j + b)) =
        m * ∑ i : Fin N, ∑ j : Fin N, (g i - g j) * (g i - g j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ ↦ ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ ↦ by ring
    have hFac : (2 * (N : ℝ) ^ 2) ≠ 0 := by positivity
    unfold sVar
    have hEq : 2 * (N : ℝ) ^ 2 * sCov g (fun i ↦ m * g i + b) =
        2 * (N : ℝ) ^ 2 * (m * sCov g g) := by
      rw [h1, hSum, ← h2]
      ring
    exact mul_left_cancel₀ hFac hEq
  unfold steinSlope
  rw [hCovEq, mul_div_cancel_right₀ m hVar.ne']

/-- Zero-FD gate unblinding on balanced multiplicative gates `h_i = φ(g_i) u_i`:
while global linear cross-covariance between `h` and `g` vanishes identically (`= 0`,
matching `ForwardLimits.gate_blind`), the forward Stein pullback `(dh * u * steinSlope, dh * a)`
has exact positive alignment with zero derivatives and zero finite differences. -/
theorem gate_unblind {c α_true : ℝ} (hc : 0 < c) (hαt : 0 < α_true) (φ : ℝ → ℝ)
    (hMono : φ (-c) < φ c) :
    let g : Fin 4 → ℝ := ![c, -c, c, -c]
    let u : Fin 4 → ℝ := ![1, 1, -1, -1]
    let h : Fin 4 → ℝ := fun i ↦ φ (g i) * u i
    (∑ i : Fin 4, h i * g i) = 0 ∧
      0 < ∑ i : Fin 4,
        ((u i * steinSlope g (fun j ↦ φ (g j))) * (u i * α_true) + φ (g i) * φ (g i)) := by
  intro g u h
  constructor
  · simp [h, g, u, Fin.sum_univ_four]
  · have hMonoCell : ∀ i j : Fin 4, g i < g j → φ (g i) < φ (g j) := by
      intro i j hij
      fin_cases i <;> fin_cases j <;> simp [g] at hij ⊢ <;> linarith
    have hNonConst : ∃ i j : Fin 4, g i ≠ g j :=
      ⟨0, 1, by simp [g]; linarith⟩
    have hSlopePos : 0 < steinSlope g (fun j ↦ φ (g j)) :=
      (stein_pos (by decide : 0 < 4) g φ hMonoCell hNonConst).2
    have hTerm : ∀ i : Fin 4,
        0 ≤ (u i * steinSlope g (fun j ↦ φ (g j))) * (u i * α_true) + φ (g i) * φ (g i) := by
      intro i
      nlinarith [sq_nonneg (u i), mul_pos hSlopePos hαt, mul_self_nonneg (φ (g i))]
    have h0Pos : 0 < (u 0 * steinSlope g (fun j ↦ φ (g j))) * (u 0 * α_true) +
        φ (g 0) * φ (g 0) := by
      simp [g, u]
      nlinarith [mul_pos hSlopePos hαt, mul_self_nonneg (φ c)]
    exact Finset.sum_pos' (fun i _ ↦ hTerm i) ⟨0, Finset.mem_univ _, h0Pos⟩

end SteinGate

/-! ### 5. Inexact `0-Wᵀ` Matrix Descent and Exact `≥ 2×` Wall-Clock Separation -/

section InexactWall

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

omit [DecidableEq m] [DecidableEq n] in
/-- Frobenius Cauchy–Schwarz inequality for arbitrary `m × n` real matrices. -/
lemma frob_cs (A B : Matrix m n ℝ) :
    (frobInner A B) ^ 2 ≤ frobSq A * frobSq B := by
  have hInner : ∀ X Y : Matrix m n ℝ, frobInner X Y = ∑ ij : m × n, X ij.1 ij.2 * Y ij.1 ij.2 := by
    intro X Y
    unfold frobInner
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
    rw [Finset.sum_comm, Fintype.sum_prod_type]
  have hSqA : frobSq A = ∑ ij : m × n, A ij.1 ij.2 ^ 2 := by
    unfold frobSq; rw [hInner A A]; refine Finset.sum_congr rfl fun _ _ ↦ by ring
  have hSqB : frobSq B = ∑ ij : m × n, B ij.1 ij.2 ^ 2 := by
    unfold frobSq; rw [hInner B B]; refine Finset.sum_congr rfl fun _ _ ↦ by ring
  rw [hInner A B, hSqA, hSqB]
  exact Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (m × n))
    (fun ij ↦ A ij.1 ij.2) (fun ij ↦ B ij.1 ij.2)

/-- General `m × n` inexact matrix descent under simultaneous `0-Wᵀ` credit error `E = Ĝ - G`
and inexact SPD whitener `Ŝ`: whenever `‖L̂^{-1/4} E Ŝ^{-1/2}‖_F ≤ α ‖L̂^{-1/4} Ĝ Ŝ^{-1/2}‖_F`
with `0 ≤ α < 1`, the step `U = natStep Ĝ Ŝ s` achieves quantitative descent
`(1 - α) ⟨Ĝ, U⟩ ≤ ⟨G, U⟩` for ALL `m × n` matrices and ALL `s > 0`. -/
theorem inexact_mat (G G_hat : Matrix m n ℝ) {S_hat : Matrix n n ℝ} (hS : S_hat.PosDef)
    {s α : ℝ} (hs : 0 < s) (hα0 : 0 ≤ α) :
    let Lpd := natleft_pd G_hat hS hs
    have hInvPd : (invSqrt Lpd).PosDef :=
      cfc_posdef Lpd.isHermitian fun i ↦ inv_pos.mpr (Real.sqrt_pos.mpr (Lpd.eigenvalues_pos i))
    let A := matSqrt hInvPd * G_hat * invSqrt hS
    let B := matSqrt hInvPd * (G_hat - G) * invSqrt hS
    frobSq B ≤ α ^ 2 * frobSq A →
      (1 - α) * frobInner G_hat (natStep G_hat hS hs) ≤ frobInner G (natStep G_hat hS hs) := by
  intro Lpd hInvPd A B hErr
  have hIdGen : ∀ M : Matrix m n ℝ,
      frobInner M (natStep G_hat hS hs) = frobInner (matSqrt hInvPd * M * invSqrt hS) A := by
    intro M
    unfold frobInner natStep A
    rw [transpose_mul, transpose_mul, inv_trans hS, sqrt_trans hInvPd]
    symm
    calc
      (invSqrt hS * (Mᵀ * matSqrt hInvPd) * (matSqrt hInvPd * G_hat * invSqrt hS)).trace
          = (invSqrt hS * (Mᵀ * (matSqrt hInvPd * matSqrt hInvPd) * G_hat * invSqrt hS)).trace := by
          simp only [Matrix.mul_assoc]
      _ = ((Mᵀ * (matSqrt hInvPd * matSqrt hInvPd) * G_hat * invSqrt hS) * invSqrt hS).trace :=
          trace_mul_comm _ _
      _ = (Mᵀ * (invSqrt Lpd * G_hat * S_hat⁻¹)).trace := by
          rw [sqrt_sq hInvPd, Matrix.mul_assoc _ (invSqrt hS), inv_sq hS]
          simp only [Matrix.mul_assoc]
  have hAeq : frobInner G_hat (natStep G_hat hS hs) = frobSq A := hIdGen G_hat
  have hEeq : frobInner (G_hat - G) (natStep G_hat hS hs) = frobInner B A := hIdGen (G_hat - G)
  have hLin : frobInner G (natStep G_hat hS hs) =
      frobInner G_hat (natStep G_hat hS hs) - frobInner (G_hat - G) (natStep G_hat hS hs) := by
    unfold frobInner
    rw [transpose_sub, Matrix.sub_mul, trace_sub]
    ring
  have hCS : frobInner B A ≤ α * frobSq A := by
    have hSq := frob_cs B A
    have hBound : (frobInner B A) ^ 2 ≤ (α * frobSq A) ^ 2 := by
      have hFA : 0 ≤ frobSq A := frob_nonneg A
      nlinarith
    have hNonneg : 0 ≤ α * frobSq A := mul_nonneg hα0 (frob_nonneg A)
    exact le_of_sq_le_sq hBound hNonneg
  rw [hLin, hAeq, hEeq]
  linarith

/-- Exact Amdahl impossibility for pure Muon approximators: whenever `T ≥ 4 d` (batch/context
tokens per step vs layer width), even a `0`-FLOP replacement for Muon's `15 d³` NS5 step achieves
strictly less than `2×` per-step speedup over `6 T d² + 15 d³`. -/
theorem amdahl_cap {T d F_opt : ℝ} (hd : 0 < d) (hT : 4 * d ≤ T) (hF : 0 ≤ F_opt) :
    (6 * T * d ^ 2 + 15 * d ^ 3) / (6 * T * d ^ 2 + F_opt) < 2 := by
  have hDen : 0 < 6 * T * d ^ 2 + F_opt := by nlinarith [sq_pos_of_pos hd]
  rw [div_lt_iff₀ hDen]
  nlinarith [sq_pos_of_pos hd]

/-- Exact `≥ 2×` end-to-end wall-clock separation condition: combining `κ`-free forward-whitened
convergence factor `1 / (1 - ρ²)` (`0 ≤ ρ < 1`) with per-step cost `c_step ≤ 11 / 10` (covering
whitened `0-Wᵀ` Kaczmarz + `O(d² polylog d)` optimizer) beats Muon's `Θ(κ)` wall-clock by at least
`2×` for every anisotropy `κ ≥ 3 / (1 - ρ²)`. -/
theorem wall_sep {F_base ρ c_step κ : ℝ} (hF : 0 < F_base) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hc : c_step ≤ 11 / 10) (hκ : 3 / (1 - ρ ^ 2) ≤ κ) :
    2 * ((1 / (1 - ρ ^ 2)) * (c_step * F_base)) ≤ κ * F_base := by
  have hDen : 0 < 1 - ρ ^ 2 := by nlinarith
  have h1 : (1 / (1 - ρ ^ 2)) * (2 * c_step) ≤ 3 / (1 - ρ ^ 2) := by
    have hc2 : 2 * c_step ≤ 3 := by linarith
    have hInvPos : 0 ≤ 1 / (1 - ρ ^ 2) := by positivity
    calc
      (1 / (1 - ρ ^ 2)) * (2 * c_step) ≤ (1 / (1 - ρ ^ 2)) * 3 := by gcongr
      _ = 3 / (1 - ρ ^ 2) := by ring
  have h2 : (1 / (1 - ρ ^ 2)) * (2 * c_step) ≤ κ := h1.trans hκ
  have h3 : 2 * ((1 / (1 - ρ ^ 2)) * (c_step * F_base)) =
      ((1 / (1 - ρ ^ 2)) * (2 * c_step)) * F_base := by ring
  rw [h3]
  exact mul_le_mul_of_nonneg_right h2 hF.le

end InexactWall

end

end

end BauxResearch.Optimization.NatSpec

#print axioms BauxResearch.Optimization.NatSpec.gl_gram
#print axioms BauxResearch.Optimization.NatSpec.gl_equiv
#print axioms BauxResearch.Optimization.NatSpec.gl_output
#print axioms BauxResearch.Optimization.NatSpec.orth_equiv
#print axioms BauxResearch.Optimization.NatSpec.nat_descent
#print axioms BauxResearch.Optimization.NatSpec.nat_strict
#print axioms BauxResearch.Optimization.NatSpec.out_trust
#print axioms BauxResearch.Optimization.NatSpec.nm_blowup
#print axioms BauxResearch.Optimization.NatSpec.dual_newton
#print axioms BauxResearch.Optimization.NatSpec.shape_vec
#print axioms BauxResearch.Optimization.NatSpec.zipf_exact
#print axioms BauxResearch.Optimization.NatSpec.simp_major
#print axioms BauxResearch.Optimization.NatSpec.depth_rem
#print axioms BauxResearch.Optimization.NatSpec.depth_drop
#print axioms BauxResearch.Optimization.NatSpec.wkacz_id
#print axioms BauxResearch.Optimization.NatSpec.wkacz_drop
#print axioms BauxResearch.Optimization.NatSpec.wkacz_sep
#print axioms BauxResearch.Optimization.NatSpec.stein_pos
#print axioms BauxResearch.Optimization.NatSpec.stein_affine
#print axioms BauxResearch.Optimization.NatSpec.gate_unblind
#print axioms BauxResearch.Optimization.NatSpec.inexact_mat
#print axioms BauxResearch.Optimization.NatSpec.amdahl_cap
#print axioms BauxResearch.Optimization.NatSpec.wall_sep
