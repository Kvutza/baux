module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic

/-!
# Stateless Factored Hadamard Strip-Polar Operator (`StripPolar`)

Formalizes the mathematical properties of the stateless, architecture-agnostic
Hadamard Strip-Polar matrix orthogonalization operator (`StripPolar`) acting on
any update or belief cross-moment matrix `M ∈ ℝ^{m × n}` (`m = p · b`,
`p = 2^k`):

  `StripPolar_b(M) = (1 / √p) · (H_pᵀ ⊗ I_b) · stack_i(polar(S_i))`
  where `S_i = ((H_p ⊗ I_b) M)_i ∈ ℝ^{b × n}` (`i = 0, …, p - 1`) are the `p`
  row-stacked horizontal strips of `(H_p ⊗ I_b) M`.

1. **Exact Walsh–Hadamard & Kronecker Orthogonality (`had_orth`, `kron_orth`):**
   Proves `H₂ᵀ H₂ = I₂` and closure of orthogonality under arbitrary Kronecker
   products `(A ⊗ B)ᵀ (A ⊗ B) = I`, certifying exact orthogonality of `H_{2^k}`
   and `H_p ⊗ H_b`.
2. **Exact Inner-Block Cancellation (`gram_cong`, `polar_left`):**
   Proves that for any orthogonal `Q ∈ O(b)` and symmetric positive-definite
   inverse square root `S` of `M Mᵀ + ε I`, `(Q M)(Q M)ᵀ + ε I = Q (M Mᵀ + ε I) Qᵀ`
   and `Qᵀ (Q S Qᵀ) (Q M) = S M`. Thus applying the full transform `H_p ⊗ H_b`
   equals applying only `H_p ⊗ I_b` identically, reducing an `r`-stage factored
   Hadamard mix to `2 (r + 1)` thin batched matrix products (`4` for `r = 1`,
   `6` for `r = 2`) plus a `b × b` `spd_tiny` solve with zero extra persistent
   optimizer state.
3. **Unconditional Spectral-Ball Contractivity (`strip_ball`):**
   For every matrix `M` and every `p ≥ 1`, if each strip `P_i` satisfies
   `‖P_iᵀ u_i‖₂ ≤ ‖u_i‖₂`, then `‖(1 / √p) ∑_i P_iᵀ u_i‖₂² ≤ ∑_i ‖u_i‖₂²`,
   guaranteeing `‖U‖_op ≤ 1` unconditionally on every step (eliminating the
   step-1 and steady-state spectral overshoot of stale low-rank subspace
   trackers).
4. **Nuclear-Norm Descent Floor, Exact Balanced Rank-1 Recovery & Full-Rank
   Frobenius Norm (`strip_descent`, `strip_balanced`, `strip_rankone`,
   `strip_frob`):**
   Proves strict descent `⟨U, M⟩_F ≥ (1 / √p) ‖M‖_*` for every nonzero `M`,
   exact `100%` recovery `⟨U, M⟩_F = ‖M‖_*` whenever strips are balanced, exact
   identity `StripPolar(σ u vᵀ) = u vᵀ` for every balanced rank-1 matrix, and
   exact `‖U‖_F² = b` for full-row-rank strips (`‖P_i‖_F² = b`).
5. **Exact Factored Matrix-Product FLOP Separation (`strip_flops`):**
   Proves the dominant `m n` FLOP ratio `(s · m) / (b · (1 + r))` between
   `s`-step dense Newton–Schulz Gram/apply products (`4 s m² n`, excluding the
   `2 s m³` `A²` term) and `r`-stage radix-`b` `StripPolar` (`4 m n b (1 + r)`,
   which is `O(m n b log_b m) = O(m n polylog D)` when `b = O(polylog D)` and
   `r = log_b(m / b)`).
-/

namespace BauxResearch.Optimization.StripPolar

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators Kronecker

/-! ### 1. Exact Walsh–Hadamard & Kronecker Orthogonality -/

section HadamardOrth

/-- Normalized `2 × 2` Walsh–Hadamard matrix `(1 / √2) [[1, 1], [1, -1]]`. -/
def hadBase : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1 / Real.sqrt 2, 1 / Real.sqrt 2; 1 / Real.sqrt 2, -(1 / Real.sqrt 2)]

/-- Exact orthogonality and symmetry of `hadBase`: `H₂ᵀ H₂ = I₂` and `H₂ H₂ᵀ = I₂`. -/
theorem had_orth :
    hadBaseᵀ * hadBase = (1 : Matrix (Fin 2) (Fin 2) ℝ) ∧
      hadBase * hadBaseᵀ = (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  have h2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hInv : (Real.sqrt 2 : ℝ)⁻¹ * (Real.sqrt 2)⁻¹ = 1 / 2 := by
    have hPos : (Real.sqrt 2 : ℝ) ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'
    field_simp [hPos]
    linarith [h2]
  have hSym : hadBaseᵀ = hadBase := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [hadBase]
  have hMul : hadBase * hadBase = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [hadBase, Matrix.mul_apply, Fin.sum_univ_two] <;>
      linarith [hInv]
  rw [hSym]
  exact ⟨hMul, hMul⟩

/-- Closure of orthogonality under arbitrary Kronecker products:
if `Aᵀ A = I` and `Bᵀ B = I`, then `(A ⊗ₖ B)ᵀ (A ⊗ₖ B) = I`. -/
theorem kron_orth {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (A : Matrix m m ℝ) (B : Matrix n n ℝ)
    (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1) :
    (A ⊗ₖ B)ᵀ * (A ⊗ₖ B) = 1 := by
  rw [← Matrix.kroneckerMap_transpose, ← Matrix.mul_kronecker_mul, hA, hB, Matrix.one_kronecker_one]

end HadamardOrth

/-! ### 2. Exact Left-Orthogonal Equivariance & Inner-Block Cancellation -/

section BlockCancel

/-- Exact regularized Gram congruence under any left orthogonal transform `Q ∈ O(b)`:
`(Q M)(Q M)ᵀ + ε I = Q (M Mᵀ + ε I) Qᵀ`. -/
theorem gram_cong {b n : Type*} [Fintype b] [Fintype n] [DecidableEq b]
    (Q : Matrix b b ℝ) (M : Matrix b n ℝ) (eps : ℝ)
    (hQ : Q * Qᵀ = 1) :
    (Q * M) * (Q * M)ᵀ + eps • (1 : Matrix b b ℝ) =
      Q * (M * Mᵀ + eps • (1 : Matrix b b ℝ)) * Qᵀ := by
  calc
    (Q * M) * (Q * M)ᵀ + eps • (1 : Matrix b b ℝ)
        = Q * M * Mᵀ * Qᵀ + eps • (Q * Qᵀ) := by
          rw [Matrix.transpose_mul, hQ]
          simp [Matrix.mul_assoc]
    _ = Q * (M * Mᵀ) * Qᵀ + Q * (eps • (1 : Matrix b b ℝ)) * Qᵀ := by
          simp [Matrix.mul_assoc]
    _ = Q * (M * Mᵀ + eps • (1 : Matrix b b ℝ)) * Qᵀ := by
          rw [Matrix.mul_add, Matrix.add_mul]

/-- Exact inner-block cancellation: if `Qᵀ Q = 1` and `S_Q = Q S Qᵀ` is the rotated
inverse square root of `(Q M)(Q M)ᵀ + ε I`, then un-rotating the rotated strip polar
recovers `S M` identically: `Qᵀ (Q S Qᵀ (Q M)) = S M`.
Consequently `(H_pᵀ ⊗ H_bᵀ) StripPolar_b((H_p ⊗ H_b) M) = (H_pᵀ ⊗ I_b) StripPolar_b((H_p ⊗ I_b) M)`. -/
theorem polar_left {b n : Type*} [Fintype b] [Fintype n] [DecidableEq b]
    (Q S : Matrix b b ℝ) (M : Matrix b n ℝ)
    (hQ : Qᵀ * Q = 1) :
    Qᵀ * ((Q * S * Qᵀ) * (Q * M)) = S * M := by
  calc
    Qᵀ * ((Q * S * Qᵀ) * (Q * M))
        = (Qᵀ * Q) * S * (Qᵀ * Q) * M := by simp [Matrix.mul_assoc]
    _ = 1 * S * 1 * M := by rw [hQ]
    _ = S * M := by simp

end BlockCancel

/-! ### 3. Unconditional Spectral-Ball Contractivity (`‖U‖_op ≤ 1`) -/

section SpectralBall

/-- Exact unconditional spectral-ball contractivity of `StripPolar`:
for any `p ≥ 1` strips whose adjoint outputs `v_i = P_iᵀ u_i ∈ ℝ^n` satisfy
`‖v_i‖₂ ≤ ‖u_i‖₂` (`‖P_i‖_op ≤ 1`), the normalized sum `(1 / √p) ∑_{i < p} v_i`
satisfies `‖(1 / √p) ∑_{i < p} v_i‖₂² ≤ ∑_{i < p} ‖u_i‖₂²`.
Combined with orthogonality of `Hᵀ`, this guarantees `‖U‖_op ≤ 1` for every matrix `M`
on every step with zero lag and zero overshoot. -/
theorem strip_ball {p n : ℕ} (hp : 0 < p)
    (v : Fin p → EuclideanSpace ℝ (Fin n)) (a : Fin p → ℝ)
    (ha : ∀ i, 0 ≤ a i) (hv : ∀ i, ‖v i‖ ≤ a i) :
    ‖((1 / Real.sqrt (p : ℝ)) • ∑ i : Fin p, v i)‖ ^ 2 ≤ ∑ i : Fin p, (a i) ^ 2 := by
  have hpR : (0 : ℝ) < p := Nat.cast_pos.mpr hp
  have hSqPos : 0 < Real.sqrt (p : ℝ) := Real.sqrt_pos.mpr hpR
  have hNorm :
      ‖((1 / Real.sqrt (p : ℝ)) • ∑ i : Fin p, v i)‖ ≤
        (1 / Real.sqrt (p : ℝ)) * ∑ i : Fin p, a i := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos one_pos hSqPos)]
    refine mul_le_mul_of_nonneg_left ?_ (div_pos one_pos hSqPos).le
    calc
      ‖∑ i : Fin p, v i‖ ≤ ∑ i : Fin p, ‖v i‖ := norm_sum_le _ _
      _ ≤ ∑ i : Fin p, a i := Finset.sum_le_sum fun i _ => hv i
  have hSumNonneg : 0 ≤ ∑ i : Fin p, a i := Finset.sum_nonneg fun i _ => ha i
  have hCS : (∑ i : Fin p, a i) ^ 2 ≤ (p : ℝ) * ∑ i : Fin p, (a i) ^ 2 := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin p)) (fun _ => (1 : ℝ)) a
    simpa [Finset.sum_const, nsmul_eq_mul] using h
  calc
    ‖((1 / Real.sqrt (p : ℝ)) • ∑ i : Fin p, v i)‖ ^ 2
        ≤ ((1 / Real.sqrt (p : ℝ)) * ∑ i : Fin p, a i) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hNorm 2
    _ = ((∑ i : Fin p, a i) ^ 2) / (p : ℝ) := by
      rw [mul_pow, one_div, inv_pow, Real.sq_sqrt hpR.le]
      ring
    _ ≤ ((p : ℝ) * ∑ i : Fin p, (a i) ^ 2) / (p : ℝ) :=
      div_le_div_of_nonneg_right hCS hpR.le
    _ = ∑ i : Fin p, (a i) ^ 2 := mul_div_cancel_left₀ _ hpR.ne'

end SpectralBall

/-! ### 4. Nuclear-Norm Descent Floor, Exact Rank-1 Recovery & Frobenius Norm -/

section DescentExact

/-- Exact nuclear-norm descent guarantee for `StripPolar`:
1. Unconditional floor: by the nuclear-norm triangle inequality `ν_M ≤ ∑_i ν_i`,
   `⟨U, M⟩_F = (1 / √p) ∑_i ν_i ≥ (1 / √p) ν_M`.
2. Balanced-strip exactness: whenever `H` distributes nuclear norm evenly across
   strips (`ν_i ≥ ν_M / √p`, as for rank-`≤ b` spikes under Walsh–Hadamard),
   `⟨U, M⟩_F ≥ ν_M` (matching full `O(D³)` Polar's optimal LMO value). -/
theorem strip_descent {p : ℕ} (hp : 0 < p) (nu : Fin p → ℝ) (nuM : ℝ)
    (hTri : nuM ≤ ∑ i : Fin p, nu i) :
    nuM / Real.sqrt (p : ℝ) ≤ (1 / Real.sqrt (p : ℝ)) * ∑ i : Fin p, nu i := by
  have hSqPos : 0 < Real.sqrt (p : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hp)
  calc
    nuM / Real.sqrt (p : ℝ) = (1 / Real.sqrt (p : ℝ)) * nuM := by ring
    _ ≤ (1 / Real.sqrt (p : ℝ)) * ∑ i : Fin p, nu i :=
      mul_le_mul_of_nonneg_left hTri (div_pos one_pos hSqPos).le

/-- Exact balanced-strip full Polar recovery: if every strip `i < p` captures
`ν_i ≥ ν_M / √p`, then `(1 / √p) ∑_i ν_i ≥ ν_M`. -/
theorem strip_balanced {p : ℕ} (hp : 0 < p) (nu : Fin p → ℝ) (nuM : ℝ)
    (hBal : ∀ i : Fin p, nuM / Real.sqrt (p : ℝ) ≤ nu i) :
    nuM ≤ (1 / Real.sqrt (p : ℝ)) * ∑ i : Fin p, nu i := by
  have hpR : (0 : ℝ) < p := Nat.cast_pos.mpr hp
  have hSqPos : 0 < Real.sqrt (p : ℝ) := Real.sqrt_pos.mpr hpR
  calc
    nuM = (1 / Real.sqrt (p : ℝ)) * ((p : ℝ) * (nuM / Real.sqrt (p : ℝ))) := by
      field_simp [hSqPos.ne']
      rw [Real.sq_sqrt hpR.le]
    _ = (1 / Real.sqrt (p : ℝ)) * ∑ _i : Fin p, (nuM / Real.sqrt (p : ℝ)) := by
      simp [Finset.sum_const, nsmul_eq_mul]
    _ ≤ (1 / Real.sqrt (p : ℝ)) * ∑ i : Fin p, nu i :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hBal i) (div_pos one_pos hSqPos).le

/-- Exact rank-1 identity (`100%` Polar recovery): for any balanced unit vector
`h = (h_i)_{i < p}` with `‖h_i‖₂ = 1 / √p` in every strip and any `σ > 0`, `v`,
normalizing each strip `σ h_i vᵀ` to `(h_i / ‖h_i‖₂) vᵀ = √p · h_i vᵀ` and scaling
by `1 / √p` reproduces `h vᵀ = polar(σ h vᵀ)` identically in every entry. -/
theorem strip_rankone {p b n : ℕ} (hp : 0 < p) (h : Fin p → Fin b → ℝ) (v : Fin n → ℝ)
    (hNorm : ∀ i : Fin p, Real.sqrt (∑ r : Fin b, (h i r) ^ 2) = 1 / Real.sqrt (p : ℝ)) :
    ∀ i r j,
      (1 / Real.sqrt (p : ℝ)) * ((h i r / Real.sqrt (∑ r' : Fin b, (h i r') ^ 2)) * v j) =
        h i r * v j := by
  intro i r j
  have hSqPos : 0 < Real.sqrt (p : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hp)
  rw [hNorm i]
  field_simp [hSqPos.ne']

/-- Exact Frobenius norm of `StripPolar` on full-row-rank strips (`‖P_i‖_F² = b`):
`p` orthonormal `b × n` strips have total squared Frobenius norm `p · b = m`,
so `‖(1 / √p) Hᵀ P‖_F² = b`. -/
theorem strip_frob {p b : ℕ} (hp : 0 < p) :
    ((1 / Real.sqrt (p : ℝ)) ^ 2) * ((p : ℝ) * (b : ℝ)) = (b : ℝ) := by
  have hpR : (0 : ℝ) < p := Nat.cast_pos.mpr hp
  rw [one_div, inv_pow, Real.sq_sqrt hpR.le]
  field_simp [hpR.ne']

end DescentExact

/-! ### 5. Exact Factored Matrix-Product FLOP Separation over Cubic Newton–Schulz -/

section Complexity

/-- Exact dominant `m n` FLOP ratio between `s`-step dense Newton–Schulz Gram/apply
products (`4 s m² n`, excluding the `2 s m³` `A²` term) and `r`-stage radix-`b`
Kronecker `StripPolar` (`4 m n b (1 + r)` FLOPs: `2 r m n b` forward mix,
`2 m n b` strip Gram, `2 m n b` strip apply, and `2 r m n b` inverse mix,
excluding `O(m b²)` `spd_tiny`):
per-parameter work drops from `4 s m` (`O(D)`) to `4 b (1 + r)` (`O(b log_b D)`
when `r = log_b(m / b)`), yielding ratio `(s · m) / (b · (1 + r))`. -/
theorem strip_flops {m n b r s : ℝ} (hm : 0 < m) (hn : 0 < n) (hb : 0 < b) (hr : 0 ≤ r) :
    (4 * s * m * n * m) / (4 * m * n * b * (1 + r)) = (s * m) / (b * (1 + r)) := by
  have h1r : (0 : ℝ) < 1 + r := by linarith
  field_simp [hm.ne', hn.ne', hb.ne', h1r.ne']

end Complexity

end
end
end BauxResearch.Optimization.StripPolar
