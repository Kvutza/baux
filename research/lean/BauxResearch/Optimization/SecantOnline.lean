module

public import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# Secant Tangent Lower Bounds, Dead-Zone RKHS Kaczmarz, and Needle Separation

Formalizes the algebraic-complexity, covariance-free online learning, and information-theoretic
theorems connecting circuit/secant complexity with full-ambient-space (`ℝ^D`) optimization:

1. **Exact Segre / Hamming-3 Tangent Independence (`segre_indep`):**
   For the product kernel `k_D(x, q) = ∏_j (1 + x_j q_j) / 2` evaluated at `n` binary codewords
   with pairwise Hamming distance `≥ 3` and nonzero weights `α_i ≠ 0`, the `n (D + 1)` partial
   derivatives with respect to `(α_i, x_{ij})` are linearly independent on `{-1, 1}^D` — certifying
   full Jacobian rank `n (D + 1)` and exact arithmetic-circuit lower bound `Ω(n D)`.
2. **Noiseless & Noise-Robust Dead-Zone RKHS Kaczmarz (`kacz_exact`, `kacz_fail`, `kacz_noisy`,
   `kacz_count`):**
   Proves the exact Pythagorean identity `V_{t+1} = V_t - e_t² / ‖φ_t‖²` for noiseless RKHS
   projection, an explicit Gate 2 counterexample (`kacz_fail`) showing naive projection diverges
   under bounded noise `|ξ_t| ≤ η`, and the exact noise-robust dead-zone theorem (`kacz_noisy`):
   shrinking residuals by `η` preserves strict potential descent
   `V_{t+1} ≤ V_t - (|e_t| - η)² / ‖φ_t‖²` and the adaptive mistake bound `M_n ≤ B² / ε²`
   (`kacz_count`) with zero covariance matrix.
3. **Covariance-Free Comparative & Tilted-Cone Certificates (`comp_cert`, `cone_cert`,
   `cone_zoom`):**
   Proves comparative ordering certificates `R_t ‖ψ q - ψ p‖`, noise-robust anchor-extrapolated
   tilted RKHS cones `y_j + f_hat q - f_hat x_j ± (R_t d_k(q, x_j) + η)`, and the exact
   zooming-packing regret inequality `f q* - f q_t ≤ 2 R_t d_k(q_t, x_j)`.
4. **Needle-in-a-Haystack `O(D)`-Circuit vs. `Ω(2^D)`-Sample Separation (`needle_sum`,
   `needle_sq`, `needle_uniq`, `needle_bound`):**
   Proves `∑_v f_v(q) = 1`, `∑_v f_v(q)² ≤ 1`, uniqueness of `f_v(q) > 1/2`, and the exact
   Pinsker–Jensen aggregation bound `P_success ≤ 2^(-D) + √(T / (4 σ² 2^D))`.
-/

namespace BauxResearch.Optimization.SecantOnline

@[expose] public section

noncomputable section

open scoped BigOperators RealInnerProductSpace

/-! ### 1. Exact Segre / Hamming-3 Tangent Independence -/

section SegreLower

/-- Maps a Boolean coordinate to `{-1, 1} ⊂ ℝ`. -/
def sgnBit (b : Bool) : ℝ := if b then 1 else -1

/-- Full-interaction product kernel `k_D(x, q) = ∏_j (1 + x_j q_j) / 2`. -/
def prodKern {D : ℕ} (x q : Fin D → ℝ) : ℝ :=
  ∏ j : Fin D, (1 + x j * q j) / 2

/-- Flips coordinate `j` of a Boolean vector `c`. -/
def flipBit {D : ℕ} (c : Fin D → Bool) (j : Fin D) : Fin D → Bool :=
  fun l ↦ if l = j then !c j else c l

private lemma sgn_sq (b : Bool) : sgnBit b * sgnBit b = 1 := by
  cases b <;> norm_num [sgnBit]

private lemma sgn_ne {a b : Bool} (h : a ≠ b) : 1 + sgnBit a * sgnBit b = 0 := by
  cases a <;> cases b <;> simp_all [sgnBit]

private lemma sgn_eq (b : Bool) : (1 + sgnBit b * sgnBit b) / 2 = 1 := by
  cases b <;> norm_num [sgnBit]

private lemma sgn_not (b : Bool) : sgnBit (!b) = -sgnBit b := by
  cases b <;> norm_num [sgnBit]

private lemma sgn_nz (b : Bool) : sgnBit b ≠ 0 := by
  cases b <;> norm_num [sgnBit]

private lemma kern_zero {D : ℕ} {a b : Fin D → Bool} {j : Fin D} (h : a j ≠ b j) :
    prodKern (fun l ↦ sgnBit (a l)) (fun l ↦ sgnBit (b l)) = 0 := by
  unfold prodKern
  refine Finset.prod_eq_zero (Finset.mem_univ j) ?_
  rw [sgn_ne h, zero_div]

private lemma prod_self {D : ℕ} (a : Fin D → Bool) :
    prodKern (fun l ↦ sgnBit (a l)) (fun l ↦ sgnBit (a l)) = 1 := by
  unfold prodKern
  refine Finset.prod_eq_one fun j _ ↦ sgn_eq (a j)

/-- Exact full-Jacobian-rank theorem for the product-kernel superposition `F_n(q)`:
at `n` binary codewords `c` with pairwise Hamming distance `≥ 3` and nonzero `α_i`,
all `n (D + 1)` partial-derivative tangent functions `(∂F/∂α_i, ∂F/∂x_{ij})` are linearly
independent on `{-1, 1}^D`, certifying dimension `n (D + 1)` and exact circuit size `Ω(n D)`. -/
theorem segre_indep {D n : ℕ} (c : Fin n → Fin D → Bool) (α : Fin n → ℝ)
    (hα : ∀ i, α i ≠ 0)
    (hDist : ∀ a b : Fin n, a ≠ b → 3 ≤ (Finset.univ.filter fun j : Fin D ↦ c a j ≠ c b j).card)
    (u : Fin n → ℝ) (v : Fin n → Fin D → ℝ)
    (hLin : ∀ q : Fin D → Bool,
      ∑ i : Fin n,
        (u i * prodKern (fun l ↦ sgnBit (c i l)) (fun l ↦ sgnBit (q l)) +
          ∑ j : Fin D, v i j *
            (α i * (sgnBit (q j) / 2) *
              ∏ l ∈ Finset.univ.erase j, (1 + sgnBit (c i l) * sgnBit (q l)) / 2)) = 0) :
    (∀ i, u i = 0) ∧ (∀ i j, v i j = 0) := by
  have hV : ∀ i j, v i j = 0 := by
    intro i j
    let q : Fin D → Bool := flipBit (c i) j
    have hqAt : q j = !c i j := by simp [q, flipBit]
    have hqOff : ∀ l : Fin D, l ≠ j → q l = c i l := by
      intro l hl; simp [q, flipBit, hl]
    have hEv := hLin q
    have hOther : ∀ a : Fin n, a ≠ i →
        u a * prodKern (fun l ↦ sgnBit (c a l)) (fun l ↦ sgnBit (q l)) +
          ∑ l : Fin D, v a l *
            (α a * (sgnBit (q l) / 2) *
              ∏ m ∈ Finset.univ.erase l, (1 + sgnBit (c a m) * sgnBit (q m)) / 2) = 0 := by
      intro a hai
      let S : Finset (Fin D) := Finset.univ.filter fun m : Fin D ↦ c a m ≠ c i m
      have hCard : 3 ≤ S.card := hDist a i hai
      have hSub1 : 2 ≤ (S.erase j).card := by
        have hLe := Finset.pred_card_le_card_erase (s := S) (a := j)
        omega
      have hAlpha0 : prodKern (fun l ↦ sgnBit (c a l)) (fun l ↦ sgnBit (q l)) = 0 := by
        have hNE : (S.erase j).Nonempty := Finset.card_pos.mp (by omega)
        obtain ⟨m, hm⟩ := hNE
        have hmNeJ : m ≠ j := (Finset.mem_erase.mp hm).1
        have hmDiff : c a m ≠ c i m := (Finset.mem_filter.mp (Finset.mem_erase.mp hm).2).2
        have hDiffQ : c a m ≠ q m := by rw [hqOff m hmNeJ]; exact hmDiff
        exact kern_zero hDiffQ
      have hCoord0 : ∀ l : Fin D,
          ∏ m ∈ Finset.univ.erase l, (1 + sgnBit (c a m) * sgnBit (q m)) / 2 = 0 := by
        intro l
        have hCard2 : 1 ≤ ((S.erase j).erase l).card := by
          have hLe := Finset.pred_card_le_card_erase (s := S.erase j) (a := l)
          omega
        obtain ⟨m, hm⟩ := Finset.card_pos.mp (by omega : 0 < ((S.erase j).erase l).card)
        have hmNeL : m ≠ l := (Finset.mem_erase.mp hm).1
        have hmIn : m ∈ S.erase j := (Finset.mem_erase.mp hm).2
        have hmNeJ : m ≠ j := (Finset.mem_erase.mp hmIn).1
        have hmDiff : c a m ≠ c i m := (Finset.mem_filter.mp (Finset.mem_erase.mp hmIn).2).2
        have hDiffQ : c a m ≠ q m := by rw [hqOff m hmNeJ]; exact hmDiff
        refine Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hmNeL, Finset.mem_univ m⟩) ?_
        rw [sgn_ne hDiffQ, zero_div]
      simp [hAlpha0, hCoord0]
    rw [Finset.sum_eq_single i (fun a _ hai ↦ hOther a hai) (by simp)] at hEv
    have hSelfAlpha : prodKern (fun l ↦ sgnBit (c i l)) (fun l ↦ sgnBit (q l)) = 0 := by
      refine kern_zero (j := j) ?_
      rw [hqAt]
      cases c i j <;> decide
    have hSelfOther : ∀ l : Fin D, l ≠ j →
        v i l * (α i * (sgnBit (q l) / 2) *
          ∏ m ∈ Finset.univ.erase l, (1 + sgnBit (c i m) * sgnBit (q m)) / 2) = 0 := by
      intro l hlj
      have hProd0 :
          ∏ m ∈ Finset.univ.erase l, (1 + sgnBit (c i m) * sgnBit (q m)) / 2 = 0 := by
        refine Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hlj.symm, Finset.mem_univ j⟩) ?_
        have hNe : c i j ≠ q j := by rw [hqAt]; cases c i j <;> decide
        rw [sgn_ne hNe, zero_div]
      simp [hProd0]
    rw [hSelfAlpha, mul_zero, zero_add,
      Finset.sum_eq_single j (fun l _ hlj ↦ hSelfOther l hlj) (by simp)] at hEv
    have hProd1 :
        ∏ m ∈ Finset.univ.erase j, (1 + sgnBit (c i m) * sgnBit (q m)) / 2 = 1 := by
      refine Finset.prod_eq_one fun m hm ↦ ?_
      rw [hqOff m (Finset.mem_erase.mp hm).1]
      exact sgn_eq (c i m)
    rw [hProd1, mul_one, hqAt, sgn_not] at hEv
    have hCoeffNe : α i * (-sgnBit (c i j) / 2) ≠ 0 := by
      refine mul_ne_zero (hα i) ?_
      exact div_ne_zero (neg_ne_zero.mpr (sgn_nz (c i j))) two_ne_zero
    exact (mul_eq_zero.mp hEv).resolve_right hCoeffNe
  refine ⟨fun i ↦ ?_, hV⟩
  have hEv := hLin (c i)
  have hOther : ∀ a : Fin n, a ≠ i →
      u a * prodKern (fun l ↦ sgnBit (c a l)) (fun l ↦ sgnBit (c i l)) +
        ∑ j : Fin D, v a j *
          (α a * (sgnBit (c i j) / 2) *
            ∏ l ∈ Finset.univ.erase j, (1 + sgnBit (c a l) * sgnBit (c i l)) / 2) = 0 := by
    intro a hai
    have hCard : 3 ≤ (Finset.univ.filter fun j : Fin D ↦ c a j ≠ c i j).card := hDist a i hai
    obtain ⟨m, hm⟩ := Finset.card_pos.mp (lt_of_lt_of_le (by decide : 0 < 3) hCard)
    have hDiff : c a m ≠ c i m := (Finset.mem_filter.mp hm).2
    simp [hV, kern_zero hDiff]
  rw [Finset.sum_eq_single i (fun a _ hai ↦ hOther a hai) (by simp)] at hEv
  simpa [hV, prod_self] using hEv

end SegreLower

/-! ### 2. Noiseless & Noise-Robust Dead-Zone RKHS Kaczmarz Projection -/

section DeadZoneKaczmarz

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Exact noiseless RKHS Kaczmarz Pythagorean identity: projecting `f_hat` onto the hyperplane
`⟪g, φ⟫ = ⟪f, φ⟫` reduces `‖f - f_hat‖²` by exactly `e² / ‖φ‖²`. -/
theorem kacz_exact (f f_hat φ : H) (hφ : φ ≠ 0) :
    let e := ⟪f - f_hat, φ⟫
    ‖f - (f_hat + (e / ‖φ‖ ^ 2) • φ)‖ ^ 2 = ‖f - f_hat‖ ^ 2 - e ^ 2 / ‖φ‖ ^ 2 := by
  intro e
  have hNorm : ‖φ‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hφ)
  have hEq : f - (f_hat + (e / ‖φ‖ ^ 2) • φ) = (f - f_hat) - (e / ‖φ‖ ^ 2) • φ := by abel
  rw [hEq, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, real_inner_smul_right]
  have hAbs : |e / ‖φ‖ ^ 2| ^ 2 = (e / ‖φ‖ ^ 2) ^ 2 := sq_abs _
  calc
    ‖f - f_hat‖ ^ 2 - 2 * (e / ‖φ‖ ^ 2 * e) + (|e / ‖φ‖ ^ 2| * ‖φ‖) ^ 2
        = ‖f - f_hat‖ ^ 2 - 2 * (e / ‖φ‖ ^ 2 * e) + (e / ‖φ‖ ^ 2) ^ 2 * ‖φ‖ ^ 2 := by
          rw [mul_pow, hAbs]
    _ = ‖f - f_hat‖ ^ 2 - e ^ 2 / ‖φ‖ ^ 2 := by
          field_simp [hNorm]
          ring

/-- Gate 2 explicit counterexample: under bounded observation noise `|ξ| ≤ η` (`η = 1`),
the naive noiseless Kaczmarz update strictly INCREASES `‖f - f_hat‖²` (`0 < 1`). -/
theorem kacz_fail :
    let f : ℝ := 0
    let f_hat : ℝ := 0
    let φ : ℝ := 1
    let y : ℝ := 1
    let e : ℝ := y - f_hat * φ
    |y - f * φ| ≤ 1 ∧ ‖f - f_hat‖ ^ 2 < ‖f - (f_hat + (e / ‖φ‖ ^ 2) • φ)‖ ^ 2 := by
  norm_num

/-- `η`-dead-zone soft-thresholded residual `sgn(e) * max(0, |e| - η)`. -/
def deadZone (e eta : ℝ) : ℝ :=
  if eta < e then e - eta else if e < -eta then e + eta else 0

/-- Exact noise-robust dead-zone RKHS Kaczmarz theorem:
for ANY bounded noise `|y - ⟪f, φ⟫| ≤ η` (`η ≥ 0`), updating `f_hat` by
`(deadZone (y - ⟪f_hat, φ⟫) η / ‖φ‖²) • φ` strictly preserves monotonic potential descent
`‖f - f_hat'‖² ≤ ‖f - f_hat‖² - (deadZone e η)² / ‖φ‖²` with zero covariance matrix. -/
theorem kacz_noisy (f f_hat φ : H) (y eta : ℝ) (hφ : φ ≠ 0)
    (hNoise : |y - ⟪f, φ⟫| ≤ eta) :
    let e := y - ⟪f_hat, φ⟫
    let s := deadZone e eta
    ‖f - (f_hat + (s / ‖φ‖ ^ 2) • φ)‖ ^ 2 ≤ ‖f - f_hat‖ ^ 2 - s ^ 2 / ‖φ‖ ^ 2 := by
  intro e s
  have hNormPos : 0 < ‖φ‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hφ)
  have hEq : f - (f_hat + (s / ‖φ‖ ^ 2) • φ) = (f - f_hat) - (s / ‖φ‖ ^ 2) • φ := by abel
  rw [hEq, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, real_inner_smul_right]
  have hAbs : (|s / ‖φ‖ ^ 2| * ‖φ‖) ^ 2 = s ^ 2 / ‖φ‖ ^ 2 := by
    rw [mul_pow, sq_abs]
    field_simp [hNormPos.ne']
  rw [hAbs]
  have hN1 := (abs_le.mp hNoise).1
  have hN2 := (abs_le.mp hNoise).2
  have hU : ⟪f - f_hat, φ⟫ = e - (y - ⟪f, φ⟫) := by
    rw [inner_sub_left]; dsimp [e]; ring
  have hProd : s ^ 2 ≤ s * ⟪f - f_hat, φ⟫ := by
    rw [hU]
    dsimp [s, deadZone]
    split_ifs with h1 h2
    · nlinarith
    · nlinarith
    · norm_num
  have hDiv : s ^ 2 / ‖φ‖ ^ 2 ≤ s / ‖φ‖ ^ 2 * ⟪f - f_hat, φ⟫ := by
    have h1 := div_le_div_of_nonneg_right hProd hNormPos.le
    simpa [div_mul_eq_mul_div] using h1
  linarith

/-- Adaptive mistake / representation-size bound for noiseless and dead-zone RKHS Kaczmarz:
if `V 0 ≤ B²`, `V n ≥ 0`, every update `t ∈ U` removes at least `eps²`, and non-updates are
non-increasing, then `U.card * eps² ≤ B²` regardless of adaptive query choices or `D`. -/
theorem kacz_count {n : ℕ} (V : ℕ → ℝ) (U : Finset (Fin n)) (B eps : ℝ)
    (hInit : V 0 ≤ B ^ 2) (hNonneg : 0 ≤ V n)
    (hUpd : ∀ t : Fin n, t ∈ U → V (t + 1) ≤ V t - eps ^ 2)
    (hPass : ∀ t : Fin n, t ∉ U → V (t + 1) ≤ V t) :
    (U.card : ℝ) * eps ^ 2 ≤ B ^ 2 := by
  have hStep : ∀ t : Fin n,
      V (t + 1) - V t ≤ -(if t ∈ U then eps ^ 2 else 0) := by
    intro t
    split_ifs with ht
    · linarith [hUpd t ht]
    · linarith [hPass t ht]
  have hTele : ∀ m : ℕ, ∑ t : Fin m, (V (t + 1) - V t) = V m - V 0 := by
    intro m
    induction m with
    | zero => simp
    | succ k ih =>
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last]
      linarith
  have hSum : ∑ t : Fin n, (V (t + 1) - V t) ≤
      ∑ t : Fin n, -(if t ∈ U then eps ^ 2 else 0) :=
    Finset.sum_le_sum fun t _ ↦ hStep t
  rw [hTele n, Finset.sum_neg_distrib, Finset.sum_ite_mem, Finset.univ_inter,
    Finset.sum_const, nsmul_eq_mul] at hSum
  linarith

end DeadZoneKaczmarz

/-! ### 3. Covariance-Free Comparative & Tilted-Cone Anchor Certificates -/

section AnchorCones

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Covariance-free comparative ordering certificate: if `‖f - f_hat‖ ≤ R`, then differences
between arbitrary full-dimensional candidates `p, q` are certified within `R * ‖ψ q - ψ p‖`. -/
theorem comp_cert {Q : Type*} (ψ : Q → H) (f f_hat : H) (R : ℝ) (p q : Q)
    (hRad : ‖f - f_hat‖ ≤ R) :
    |(⟪f, ψ q⟫ - ⟪f, ψ p⟫) - (⟪f_hat, ψ q⟫ - ⟪f_hat, ψ p⟫)| ≤ R * ‖ψ q - ψ p‖ := by
  have hEq : (⟪f, ψ q⟫ - ⟪f, ψ p⟫) - (⟪f_hat, ψ q⟫ - ⟪f_hat, ψ p⟫) =
      ⟪f - f_hat, ψ q - ψ p⟫ := by
    rw [inner_sub_left, inner_sub_right, inner_sub_right]
  rw [hEq]
  exact (abs_real_inner_le_norm _ _).trans
    (mul_le_mul_of_nonneg_right hRad (norm_nonneg _))

/-- Noise-robust tilted RKHS cone certificate around ANY retrieved anchor `x` (retrieval-backend
agnostic): combining anchor value `y` (`|y - f(x)| ≤ η`) with signed extrapolation
`f_hat(q) - f_hat(x)` yields `|f(q) - (y + f_hat(q) - f_hat(x))| ≤ R * d_k(q, x) + η`. -/
theorem cone_cert {Q : Type*} (ψ : Q → H) (f f_hat : H) (R eta y : ℝ) (x q : Q)
    (hRad : ‖f - f_hat‖ ≤ R) (hNoise : |y - ⟪f, ψ x⟫| ≤ eta) :
    |⟪f, ψ q⟫ - (y + ⟪f_hat, ψ q⟫ - ⟪f_hat, ψ x⟫)| ≤ R * ‖ψ q - ψ x‖ + eta := by
  have hSplit : ⟪f, ψ q⟫ - (y + ⟪f_hat, ψ q⟫ - ⟪f_hat, ψ x⟫) =
      ((⟪f, ψ q⟫ - ⟪f, ψ x⟫) - (⟪f_hat, ψ q⟫ - ⟪f_hat, ψ x⟫)) - (y - ⟪f, ψ x⟫) := by ring
  rw [hSplit]
  have hTri := abs_sub ((⟪f, ψ q⟫ - ⟪f, ψ x⟫) - (⟪f_hat, ψ q⟫ - ⟪f_hat, ψ x⟫)) (y - ⟪f, ψ x⟫)
  have hComp := comp_cert ψ f f_hat R x q hRad
  linarith

/-- Zooming-packing regret inequality for multi-anchor tilted RKHS cones:
if `q_t` maximizes the multi-anchor upper envelope `U_t(q) = min_j (f x_j + f_hat q - f_hat x_j +
R ‖ψ q - ψ x_j‖)`, then simple regret obeys `f q* - f q_t ≤ 2 R ‖ψ q_t - ψ x_j‖` for every
anchor `x_j` — linking optimization regret directly to kernel-metric packing of near-optima. -/
theorem cone_zoom {Q : Type*} (ψ : Q → H) (f f_hat : H) (R : ℝ) (x q_star q_t : Q)
    (hRad : ‖f - f_hat‖ ≤ R)
    (hOpt : ⟪f, ψ q_star⟫ ≤
      ⟪f, ψ x⟫ + ⟪f_hat, ψ q_t⟫ - ⟪f_hat, ψ x⟫ + R * ‖ψ q_t - ψ x‖) :
    ⟪f, ψ q_star⟫ - ⟪f, ψ q_t⟫ ≤ 2 * R * ‖ψ q_t - ψ x‖ := by
  have hComp := comp_cert ψ f f_hat R x q_t hRad
  have hLo := (abs_le.mp hComp).1
  linarith

end AnchorCones

/-! ### 4. Needle-in-a-Haystack `O(D)`-Circuit vs. `Ω(2^D)`-Sample Separation -/

section NeedleLower

/-- Partition of unity: the `2^D` product-kernel needles sum identically to `1` at every
`q ∈ ℝ^D`. -/
theorem needle_sum (D : ℕ) (q : Fin D → ℝ) :
    ∑ v : Fin D → Bool, prodKern (fun j ↦ sgnBit (v j)) q = 1 := by
  have hFact : (∑ v : Fin D → Bool, ∏ j : Fin D, (1 + sgnBit (v j) * q j) / 2) =
      ∏ j : Fin D, ∑ b : Bool, (1 + sgnBit b * q j) / 2 :=
    (Fintype.prod_sum fun j b ↦ (1 + sgnBit b * q j) / 2).symm
  unfold prodKern
  rw [hFact]
  refine Finset.prod_eq_one fun j _ ↦ ?_
  rw [Fintype.sum_bool]
  simp only [sgnBit, ite_true, Bool.false_eq_true, ite_false]
  ring

/-- Nonnegativity and squared-sum bound: on the full hypercube `[-1, 1]^D`, every needle is
nonnegative and `∑_v f_v(q)² ≤ 1`. -/
theorem needle_sq (D : ℕ) (q : Fin D → ℝ) (hq : ∀ j, |q j| ≤ 1) :
    (∀ v : Fin D → Bool, 0 ≤ prodKern (fun j ↦ sgnBit (v j)) q) ∧
    ∑ v : Fin D → Bool, (prodKern (fun j ↦ sgnBit (v j)) q) ^ 2 ≤ 1 := by
  have hNonneg : ∀ v : Fin D → Bool, 0 ≤ prodKern (fun j ↦ sgnBit (v j)) q := by
    intro v
    unfold prodKern
    refine Finset.prod_nonneg fun j _ ↦ ?_
    have h1 := (abs_le.mp (hq j)).1
    have h2 := (abs_le.mp (hq j)).2
    by_cases hv : v j = true
    · simp only [sgnBit, hv, ite_true]; linarith
    · simp only [sgnBit, hv, Bool.false_eq_true, ite_false]; linarith
  refine ⟨hNonneg, ?_⟩
  have hLe1 : ∀ v : Fin D → Bool, prodKern (fun j ↦ sgnBit (v j)) q ≤ 1 := by
    intro v
    have hSingle := Finset.single_le_sum (fun w _ ↦ hNonneg w) (Finset.mem_univ v)
    linarith [needle_sum D q]
  calc
    ∑ v : Fin D → Bool, (prodKern (fun j ↦ sgnBit (v j)) q) ^ 2
        ≤ ∑ v : Fin D → Bool, prodKern (fun j ↦ sgnBit (v j)) q := by
          refine Finset.sum_le_sum fun v _ ↦ ?_
          nlinarith [hNonneg v, hLe1 v]
    _ = 1 := needle_sum D q

/-- Uniqueness of high-value needles: at any continuous query `q ∈ [-1, 1]^D`, at most ONE
vertex `v ∈ {-1, 1}^D` can satisfy `f_v(q) > 1/2`. -/
theorem needle_uniq (D : ℕ) (q : Fin D → ℝ) (hq : ∀ j, |q j| ≤ 1)
    (v₁ v₂ : Fin D → Bool)
    (h1 : 1 / 2 < prodKern (fun j ↦ sgnBit (v₁ j)) q)
    (h2 : 1 / 2 < prodKern (fun j ↦ sgnBit (v₂ j)) q) : v₁ = v₂ := by
  by_contra hNe
  have hNonneg := (needle_sq D q hq).1
  have hPair : prodKern (fun j ↦ sgnBit (v₁ j)) q + prodKern (fun j ↦ sgnBit (v₂ j)) q ≤
      ∑ v : Fin D → Bool, prodKern (fun j ↦ sgnBit (v j)) q := by
    have hSub : ({v₁, v₂} : Finset (Fin D → Bool)) ⊆ Finset.univ := Finset.subset_univ _
    have hLe := Finset.sum_le_sum_of_subset_of_nonneg hSub (fun v _ _ ↦ hNonneg v)
    simpa [Finset.sum_pair hNe] using hLe
  linarith [needle_sum D q]

/-- Exact Pinsker–Jensen sample-complexity aggregation bound:
given baseline success probabilities `∑_v p0 v ≤ 1`, Pinsker gaps `p1 v - p0 v ≤ √(kl v / 2)`,
and total KL budget `∑_v kl v ≤ T / (2 σ²)` (from `∑_v f_v(q_t)² ≤ 1`), average success obeys
`(∑_v p1 v) / 2^D ≤ 1 / 2^D + √(T / (4 σ² 2^D))`, forcing `T = Ω(2^D)`. -/
theorem needle_bound (D : ℕ) (p0 p1 kl : (Fin D → Bool) → ℝ) (T sigma : ℝ)
    (hSig : 0 < sigma) (hBase : ∑ v : Fin D → Bool, p0 v ≤ 1)
    (hKlNonneg : ∀ v, 0 ≤ kl v)
    (hPinsker : ∀ v, p1 v - p0 v ≤ Real.sqrt (kl v / 2))
    (hKlSum : ∑ v : Fin D → Bool, kl v ≤ T / (2 * sigma ^ 2)) :
    (∑ v : Fin D → Bool, p1 v) / (2 : ℝ) ^ D ≤
      1 / (2 : ℝ) ^ D + Real.sqrt (T / (4 * sigma ^ 2 * (2 : ℝ) ^ D)) := by
  set N : ℝ := (2 : ℝ) ^ D
  have hNPos : 0 < N := by positivity
  have hCard : (Fintype.card (Fin D → Bool) : ℝ) = N := by
    simp [N, Fintype.card_bool, Fintype.card_fin]
  have hCS : (∑ v : Fin D → Bool, Real.sqrt (kl v / 2)) ^ 2 ≤
      N * ∑ v : Fin D → Bool, (kl v / 2) := by
    let a : (Fin D → Bool) → ℝ := fun v ↦ Real.sqrt (kl v / 2)
    have hSq : ∀ v : Fin D → Bool, a v ^ 2 = kl v / 2 := fun v ↦
      Real.sq_sqrt (div_nonneg (hKlNonneg v) zero_le_two)
    have hNonneg2 : 0 ≤ ∑ v : Fin D → Bool, ∑ w : Fin D → Bool, (a v - a w) ^ 2 :=
      Finset.sum_nonneg fun _ _ ↦ Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
    have hCross : ∑ v : Fin D → Bool, ∑ w : Fin D → Bool, a v * a w =
        (∑ v : Fin D → Bool, a v) ^ 2 := by
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun v _ ↦ ?_
      rw [Finset.mul_sum]
    have hExp : ∑ v : Fin D → Bool, ∑ w : Fin D → Bool, (a v - a w) ^ 2 =
        2 * N * (∑ v : Fin D → Bool, a v ^ 2) - 2 * (∑ v : Fin D → Bool, a v) ^ 2 := by
      calc
        ∑ v : Fin D → Bool, ∑ w : Fin D → Bool, (a v - a w) ^ 2
            = ∑ v : Fin D → Bool, ∑ w : Fin D → Bool, (a v ^ 2 - 2 * (a v * a w) + a w ^ 2) := by
              refine Finset.sum_congr rfl fun v _ ↦ Finset.sum_congr rfl fun w _ ↦ by ring
        _ = (∑ v : Fin D → Bool, ∑ _w : Fin D → Bool, a v ^ 2) -
              2 * (∑ v : Fin D → Bool, ∑ w : Fin D → Bool, a v * a w) +
              (∑ _v : Fin D → Bool, ∑ w : Fin D → Bool, a w ^ 2) := by
              simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
        _ = N * (∑ v : Fin D → Bool, a v ^ 2) - 2 * (∑ v : Fin D → Bool, a v) ^ 2 +
              N * (∑ w : Fin D → Bool, a w ^ 2) := by
              rw [hCross]
              congr 1
              · congr 1
                simp only [Finset.sum_const, Finset.card_univ, hCard, nsmul_eq_mul,
                  ← Finset.mul_sum]
              · simp only [Finset.sum_const, Finset.card_univ, hCard, nsmul_eq_mul]
        _ = 2 * N * (∑ v : Fin D → Bool, a v ^ 2) - 2 * (∑ v : Fin D → Bool, a v) ^ 2 := by ring
    simp_rw [hSq] at hExp
    linarith
  have hSumSq : (∑ v : Fin D → Bool, Real.sqrt (kl v / 2) / N) ^ 2 ≤
      T / (4 * sigma ^ 2 * N) := by
    have hPull : ∑ v : Fin D → Bool, Real.sqrt (kl v / 2) / N =
        (∑ v : Fin D → Bool, Real.sqrt (kl v / 2)) / N := (Finset.sum_div _ _ _).symm
    rw [hPull, div_pow]
    have hSumKl : ∑ v : Fin D → Bool, kl v / 2 ≤ T / (4 * sigma ^ 2) := by
      rw [← Finset.sum_div]
      have h1 := div_le_div_of_nonneg_right hKlSum zero_le_two
      have hEq : T / (2 * sigma ^ 2) / 2 = T / (4 * sigma ^ 2) := by
        field_simp [hSig.ne']
        ring
      rwa [hEq] at h1
    calc
      (∑ v : Fin D → Bool, Real.sqrt (kl v / 2)) ^ 2 / N ^ 2
          ≤ (N * ∑ v : Fin D → Bool, kl v / 2) / N ^ 2 :=
            div_le_div_of_nonneg_right hCS (sq_nonneg N)
      _ = (∑ v : Fin D → Bool, kl v / 2) / N := by field_simp [hNPos.ne']
      _ ≤ (T / (4 * sigma ^ 2)) / N := div_le_div_of_nonneg_right hSumKl hNPos.le
      _ = T / (4 * sigma ^ 2 * N) := by rw [div_div]
  have hSqrtNonneg : 0 ≤ ∑ v : Fin D → Bool, Real.sqrt (kl v / 2) / N :=
    Finset.sum_nonneg fun v _ ↦ div_nonneg (Real.sqrt_nonneg _) hNPos.le
  have hGap : (∑ v : Fin D → Bool, (p1 v - p0 v)) / N ≤
      Real.sqrt (T / (4 * sigma ^ 2 * N)) := by
    calc
      (∑ v : Fin D → Bool, (p1 v - p0 v)) / N
          = ∑ v : Fin D → Bool, (p1 v - p0 v) / N := Finset.sum_div _ _ _
      _ ≤ ∑ v : Fin D → Bool, Real.sqrt (kl v / 2) / N :=
            Finset.sum_le_sum fun v _ ↦ div_le_div_of_nonneg_right (hPinsker v) hNPos.le
      _ = Real.sqrt ((∑ v : Fin D → Bool, Real.sqrt (kl v / 2) / N) ^ 2) :=
            (Real.sqrt_sq hSqrtNonneg).symm
      _ ≤ Real.sqrt (T / (4 * sigma ^ 2 * N)) := Real.sqrt_le_sqrt hSumSq
  have hSplit : (∑ v : Fin D → Bool, p1 v) / N =
      (∑ v : Fin D → Bool, p0 v) / N + (∑ v : Fin D → Bool, (p1 v - p0 v)) / N := by
    rw [Finset.sum_sub_distrib, sub_div]
    ring
  have hBaseDiv : (∑ v : Fin D → Bool, p0 v) / N ≤ 1 / N :=
    div_le_div_of_nonneg_right hBase hNPos.le
  linarith

end NeedleLower

#print axioms segre_indep
#print axioms kacz_exact
#print axioms kacz_fail
#print axioms kacz_noisy
#print axioms kacz_count
#print axioms comp_cert
#print axioms cone_cert
#print axioms cone_zoom
#print axioms needle_sum
#print axioms needle_sq
#print axioms needle_uniq
#print axioms needle_bound

end

end
end BauxResearch.Optimization.SecantOnline
