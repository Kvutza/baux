module

public import Mathlib.Data.Matrix.Mul
public import Mathlib.Tactic

/-!
# Exact Complexity and Separation Laws for Architecture-Agnostic Forward-Only Credit

Formalizes the exact finite-dimensional possibility and impossibility laws governing
strictly backprop-free, architecture-agnostic credit assignment on opaque operator graphs:

1. **Exact Rademacher Probe Moments and Depth-Variance Explosion (`rad_cov`, `rad_unbiased`,
   `rad_sq`, `kprobe_unbiased`, `kprobe_sq`, `kprobe_var`, `depth_unbiased`, `depth_var`,
   `depth_lower`, `depth_gap`):**
   For `k`-sample Rademacher activation probes `P_k = (1/k) ∑_r ξ_r ξ_rᵀ` in `ℝ^d`, proves exact
   unbiasedness, exact second moment `(1 + (d - 1) / k) ‖v‖²`, and exact `L`-layer orthogonal
   chaining second moment `(1 + (d - 1) / k)^L ‖r‖²`. Maintaining constant relative variance `≤ C`
   across depth `L` forces `k ≥ ((d - 1) / C) L = Ω(d L)` unless depth is decoupled (`L = 1`).
2. **Exact Jacobian Non-Stationarity Obstruction (`jac_align`, `jac_floor`, `jac_min`,
   `gate_blind`):**
   For any state-independent pullback matrix `G ∈ ℝ^{n × m}` (Direct Target Propagation, ridge
   inverse, global linear Kalman gain) acting on a state-dependent Jacobian `J(ω)` with mean
   `J̄ = 𝔼[J(ω)]`, proves the exact alignment identity `𝔼[⟨J(ω)ᵀ r, G r⟩] = ⟨J̄ᵀ r, G r⟩`, the exact
   Pythagorean error floor `𝔼[‖J(ω)ᵀ r - G r‖²] = ‖J̄ᵀ r - G r‖² + 𝔼[‖(J(ω) - J̄)ᵀ r‖²]`, and an
   explicit balanced-gate counterexample (`gate_blind`) where `J̄ = 0` forces identically zero
   alignment for every fixed matrix `G`.
3. **Exact Causal Suffix-Perturbation Unbiasedness and Horizon-Variance Law (`caus_unbiased`,
   `caus_var`, `win_unbiased`, `win_var`):**
   For any opaque causal sequence operator (`J t s = 0` for `t < s`), proves exact unbiasedness of
   the `O(T)` causal suffix estimator `ĝ_s = (∑_{t ≥ s} ⟨Δy_t, r_t⟩) ξ_s` for the full cross-token
   pullback `∑_{t ≥ s} J_{t,s}ᵀ r_t`, derives its exact second moment
   `m ∑_{s'} ‖∑_{t ≥ max(s, s')} J_{t,s'}ᵀ r_t‖²`, and establishes the exact bias–variance
   decomposition under any causal horizon window `S s ⊆ {t | s ≤ t}`.
4. **Exact Depth-1 Batch-Averaged Variance and Separation over Weight-Space ZO (`batch_unbiased`,
   `batch_var`, `zo_gain`, `snr_thresh`):**
   At decoupled depth (`L = 1`), averaging independent per-token `k`-probe activation estimators
   across `T` tokens is exact unbiased (even when `J̄ = 0`) with exact Frobenius variance
   `((d - 1) / (k T²)) ∑_t ‖x_t‖² ‖g_t‖²`, yielding an exact `p T` (`d_in T`) variance separation
   over weight-space Rademacher ZO on `p × d` matrices and the exact threshold
   `k T ≥ (d - 1) / (η γ)`.
-/

namespace BauxResearch.Optimization.ForwardLimits

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators

/-! ### 1. Exact Rademacher Activation Probes and Depth-Variance Explosion -/

/-- Maps a Boolean coordinate to `{-1, 1} ⊂ ℝ`. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

private lemma sgn_sq (b : Bool) : sgn b * sgn b = 1 := by
  cases b <;> norm_num [sgn]

private lemma sgn_not (b : Bool) : sgn (!b) = -sgn b := by
  cases b <;> norm_num [sgn]

private lemma sum_neg {α : Type*} [Fintype α] (σ : α → α) (hInv : Function.Involutive σ)
    (f : α → ℝ) (hNeg : ∀ x, f (σ x) = -f x) : ∑ x : α, f x = 0 := by
  have hEq : ∑ x : α, f (σ x) = ∑ x : α, f x :=
    Fintype.sum_bijective σ hInv.bijective _ _ fun _ ↦ rfl
  have hNegSum : ∑ x : α, f (σ x) = -(∑ x : α, f x) := by
    simp_rw [hNeg, Finset.sum_neg_distrib]
  linarith

/-- Uniform expectation over Rademacher vectors `ξ ∈ {-1, 1}^d`. -/
def radExp (d : ℕ) (F : (Fin d → Bool) → ℝ) : ℝ :=
  (1 / (2 : ℝ) ^ d) * ∑ ξ : Fin d → Bool, F ξ

private lemma rad_const (d : ℕ) (c : ℝ) : radExp d (fun _ ↦ c) = c := by
  unfold radExp
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin,
    nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
  have hPos : (2 : ℝ) ^ d ≠ 0 := by positivity
  field_simp [hPos]

private lemma rad_mul (d : ℕ) (c : ℝ) (F : (Fin d → Bool) → ℝ) :
    radExp d (fun ξ ↦ c * F ξ) = c * radExp d F := by
  unfold radExp
  rw [← Finset.mul_sum]
  ring

private lemma rad_sum {ι : Type*} (s : Finset ι) (d : ℕ) (F : ι → (Fin d → Bool) → ℝ) :
    radExp d (fun ξ ↦ ∑ i ∈ s, F i ξ) = ∑ i ∈ s, radExp d (F i) := by
  unfold radExp
  rw [Finset.sum_comm, Finset.mul_sum]

/-- Exact Rademacher covariance identity: `𝔼[ξ_i ξ_j] = δ_{ij}`. -/
theorem rad_cov {d : ℕ} (i j : Fin d) :
    radExp d (fun ξ ↦ sgn (ξ i) * sgn (ξ j)) = if i = j then 1 else 0 := by
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte, sgn_sq]
    exact rad_const d 1
  · simp only [hij, ↓reduceIte]
    unfold radExp
    have hZero : ∑ ξ : Fin d → Bool, sgn (ξ i) * sgn (ξ j) = 0 := by
      let σ : (Fin d → Bool) → (Fin d → Bool) := fun ξ l ↦ if l = i then !ξ i else ξ l
      refine sum_neg σ ?_ _ ?_
      · intro ξ
        funext l
        by_cases h : l = i
        · subst h; simp [σ]
        · simp [σ, h]
      · intro ξ
        simp only [σ, ↓reduceIte, Ne.symm hij, sgn_not, neg_mul]
    rw [hZero, mul_zero]

/-- Single-probe Rademacher activation estimator `P₁(ξ) v = ⟨ξ, v⟩ ξ`. -/
def probe1 {d : ℕ} (ξ : Fin d → Bool) (v : Fin d → ℝ) : Fin d → ℝ :=
  fun j ↦ (∑ i : Fin d, sgn (ξ i) * v i) * sgn (ξ j)

/-- Exact unbiasedness of the single-probe Rademacher estimator. -/
theorem rad_unbiased {d : ℕ} (v : Fin d → ℝ) (j : Fin d) :
    radExp d (fun ξ ↦ probe1 ξ v j) = v j := by
  have hExp : ∀ ξ : Fin d → Bool,
      probe1 ξ v j = ∑ i : Fin d, v i * (sgn (ξ i) * sgn (ξ j)) := by
    intro ξ
    simp only [probe1, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    ring
  simp_rw [hExp, rad_sum, rad_mul, rad_cov]
  simp

/-- Exact second moment of the single-probe Rademacher estimator: `𝔼[‖P₁ v‖²] = d ‖v‖²`. -/
theorem rad_sq {d : ℕ} (v : Fin d → ℝ) :
    radExp d (fun ξ ↦ probe1 ξ v ⬝ᵥ probe1 ξ v) = (d : ℝ) * (v ⬝ᵥ v) := by
  have hNorm : ∀ ξ : Fin d → Bool,
      probe1 ξ v ⬝ᵥ probe1 ξ v =
        (d : ℝ) * ∑ i : Fin d, ∑ l : Fin d, (v i * v l) * (sgn (ξ i) * sgn (ξ l)) := by
    intro ξ
    simp only [dotProduct, probe1]
    have hFac :
        ∑ j : Fin d, ((∑ i : Fin d, sgn (ξ i) * v i) * sgn (ξ j)) *
          ((∑ i : Fin d, sgn (ξ i) * v i) * sgn (ξ j)) =
          (d : ℝ) * ((∑ i : Fin d, sgn (ξ i) * v i) * (∑ l : Fin d, sgn (ξ l) * v l)) := by
      have hTerm : ∀ j : Fin d,
          ((∑ i : Fin d, sgn (ξ i) * v i) * sgn (ξ j)) *
            ((∑ i : Fin d, sgn (ξ i) * v i) * sgn (ξ j)) =
            (∑ i : Fin d, sgn (ξ i) * v i) * (∑ l : Fin d, sgn (ξ l) * v l) := by
        intro j
        calc
          ((∑ i : Fin d, sgn (ξ i) * v i) * sgn (ξ j)) *
              ((∑ i : Fin d, sgn (ξ i) * v i) * sgn (ξ j))
              = (∑ i : Fin d, sgn (ξ i) * v i) * (∑ l : Fin d, sgn (ξ l) * v l) *
                  (sgn (ξ j) * sgn (ξ j)) := by ring
          _ = (∑ i : Fin d, sgn (ξ i) * v i) * (∑ l : Fin d, sgn (ξ l) * v l) := by
                rw [sgn_sq, mul_one]
      simp_rw [hTerm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hFac, Finset.sum_mul]
    congr 1
    refine Finset.sum_congr rfl fun i _ ↦ ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ ↦ ?_
    ring
  simp_rw [hNorm, rad_mul, rad_sum, rad_mul, rad_cov]
  simp [dotProduct]

/-- Uniform expectation over `k` independent Rademacher vectors in `{-1, 1}^d`. -/
def kExp (k d : ℕ) (F : (Fin k → Fin d → Bool) → ℝ) : ℝ :=
  (1 / ((2 : ℝ) ^ d) ^ k) * ∑ Ξ : Fin k → Fin d → Bool, F Ξ

private lemma kexp_sum {ι : Type*} (s : Finset ι) (k d : ℕ)
    (F : ι → (Fin k → Fin d → Bool) → ℝ) :
    kExp k d (fun Ξ ↦ ∑ i ∈ s, F i Ξ) = ∑ i ∈ s, kExp k d (F i) := by
  unfold kExp
  rw [Finset.sum_comm, Finset.mul_sum]

private lemma kexp_mul (k d : ℕ) (c : ℝ) (F : (Fin k → Fin d → Bool) → ℝ) :
    kExp k d (fun Ξ ↦ c * F Ξ) = c * kExp k d F := by
  unfold kExp
  rw [← Finset.mul_sum]
  ring

private lemma kexp_sub (k d : ℕ) (F G : (Fin k → Fin d → Bool) → ℝ) :
    kExp k d (fun Ξ ↦ F Ξ - G Ξ) = kExp k d F - kExp k d G := by
  unfold kExp
  rw [Finset.sum_sub_distrib, mul_sub]

private lemma kexp_const (k d : ℕ) (c : ℝ) : kExp k d (fun _ ↦ c) = c := by
  unfold kExp
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat]
  have hPos : ((2 : ℝ) ^ d) ^ k ≠ 0 := by positivity
  field_simp [hPos]

private lemma kexp_marg {k d : ℕ} (r : Fin k) (f : (Fin d → Bool) → ℝ) :
    kExp k d (fun Ξ ↦ f (Ξ r)) = radExp d f := by
  classical
  let e : (Fin k → Fin d → Bool) ≃
      (Fin d → Bool) × (({a : Fin k // a ≠ r}) → (Fin d → Bool)) :=
    Equiv.piSplitAt r (fun _ : Fin k ↦ Fin d → Bool)
  unfold kExp radExp
  have hSum : ∑ Ξ : Fin k → Fin d → Bool, f (Ξ r) =
      ∑ p : (Fin d → Bool) × (({a : Fin k // a ≠ r}) → (Fin d → Bool)), f p.1 := by
    refine Fintype.sum_equiv e _ _ fun Ξ ↦ ?_
    rfl
  rw [hSum, Fintype.sum_prod_type]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, nsmul_eq_mul]
  rw [← Finset.mul_sum]
  have hCard : Fintype.card {a : Fin k // a ≠ r} = k - 1 := by
    rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
  rw [hCard, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat]
  have hk : 1 ≤ k := Nat.succ_le_of_lt r.pos
  have hPow : ((2 : ℝ) ^ d) ^ k = (2 : ℝ) ^ d * ((2 : ℝ) ^ d) ^ (k - 1) := by
    rw [← pow_succ', Nat.sub_add_cancel hk]
  have hPos : (2 : ℝ) ^ d ≠ 0 := by positivity
  have hPosR : ((2 : ℝ) ^ d) ^ (k - 1) ≠ 0 := by positivity
  rw [hPow]
  field_simp [hPos, hPosR]

private lemma kexp_pair {k d : ℕ} {r s : Fin k} (hrs : r ≠ s) (f g : (Fin d → Bool) → ℝ) :
    kExp k d (fun Ξ ↦ f (Ξ r) * g (Ξ s)) = radExp d f * radExp d g := by
  classical
  let e1 := Equiv.piSplitAt r (fun _ : Fin k ↦ Fin d → Bool)
  let s' : {a : Fin k // a ≠ r} := ⟨s, hrs.symm⟩
  let e2 := Equiv.piSplitAt s' (fun _ : {a : Fin k // a ≠ r} ↦ Fin d → Bool)
  let e : (Fin k → Fin d → Bool) ≃
      (Fin d → Bool) × ((Fin d → Bool) ×
        ({b : {a : Fin k // a ≠ r} // b ≠ s'} → (Fin d → Bool))) :=
    e1.trans (Equiv.prodCongr (Equiv.refl _) e2)
  unfold kExp radExp
  have hSum : ∑ Ξ : Fin k → Fin d → Bool, f (Ξ r) * g (Ξ s) =
      ∑ p : (Fin d → Bool) × ((Fin d → Bool) ×
        ({b : {a : Fin k // a ≠ r} // b ≠ s'} → (Fin d → Bool))), f p.1 * g p.2.1 := by
    refine Fintype.sum_equiv e _ _ fun Ξ ↦ ?_
    rfl
  rw [hSum, Fintype.sum_prod_type]
  simp_rw [Fintype.sum_prod_type, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
    Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul]
  have hCard1 : Fintype.card {a : Fin k // a ≠ r} = k - 1 := by
    rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
  have hCard : Fintype.card {b : {a : Fin k // a ≠ r} // b ≠ s'} = k - 2 := by
    rw [Fintype.card_subtype_compl, hCard1, Fintype.card_unique, Nat.sub_sub]
  rw [hCard, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat]
  have hFactor :
      ∑ x : Fin d → Bool, ∑ y : Fin d → Bool, ((2 : ℝ) ^ d) ^ (k - 2) * (f x * g y) =
        ((2 : ℝ) ^ d) ^ (k - 2) * ((∑ x : Fin d → Bool, f x) * (∑ y : Fin d → Bool, g y)) := by
    rw [Finset.sum_mul]
    simp_rw [Finset.mul_sum]
  rw [hFactor]
  have hk2 : 2 ≤ k := by
    have hlt : 1 < Fintype.card (Fin k) := Fintype.one_lt_card_iff.mpr ⟨r, s, hrs⟩
    rw [Fintype.card_fin] at hlt
    omega
  have hPow : ((2 : ℝ) ^ d) ^ k = (2 : ℝ) ^ d * (2 : ℝ) ^ d * ((2 : ℝ) ^ d) ^ (k - 2) := by
    have hEq : k = 2 + (k - 2) := by omega
    conv_lhs => rw [hEq, pow_add, sq]
  have hPos : (2 : ℝ) ^ d ≠ 0 := by positivity
  have hPosR : ((2 : ℝ) ^ d) ^ (k - 2) ≠ 0 := by positivity
  rw [hPow]
  field_simp [hPos, hPosR]

/-- `k`-probe averaged Rademacher activation estimator `P_k(Ξ) v = (1/k) ∑_r P₁(Ξ_r) v`. -/
def probeK {k d : ℕ} (Ξ : Fin k → Fin d → Bool) (v : Fin d → ℝ) : Fin d → ℝ :=
  fun j ↦ (1 / (k : ℝ)) * ∑ r : Fin k, probe1 (Ξ r) v j

/-- Exact unbiasedness of the `k`-probe Rademacher estimator (`k > 0`). -/
theorem kprobe_unbiased {k d : ℕ} (hk : 0 < k) (v : Fin d → ℝ) (j : Fin d) :
    kExp k d (fun Ξ ↦ probeK Ξ v j) = v j := by
  have hkPos : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  simp only [probeK]
  rw [kexp_mul, kexp_sum]
  have hEach : ∀ r : Fin k, kExp k d (fun Ξ ↦ probe1 (Ξ r) v j) = v j := fun r ↦ by
    rw [kexp_marg r (fun ξ ↦ probe1 ξ v j), rad_unbiased]
  simp_rw [hEach, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hkPos]

/-- Exact second moment of the `k`-probe Rademacher estimator:
`𝔼[‖P_k v‖²] = (1 + (d - 1) / k) ‖v‖²`. -/
theorem kprobe_sq {k d : ℕ} (hk : 0 < k) (v : Fin d → ℝ) :
    kExp k d (fun Ξ ↦ probeK Ξ v ⬝ᵥ probeK Ξ v) =
      (1 + ((d : ℝ) - 1) / (k : ℝ)) * (v ⬝ᵥ v) := by
  have hkPos : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have hExpand : ∀ Ξ : Fin k → Fin d → Bool,
      probeK Ξ v ⬝ᵥ probeK Ξ v =
        (1 / ((k : ℝ) * (k : ℝ))) *
          ∑ r : Fin k, ∑ s : Fin k, probe1 (Ξ r) v ⬝ᵥ probe1 (Ξ s) v := by
    intro Ξ
    simp only [dotProduct, probeK]
    have h1 : ∀ j : Fin d,
        ((1 / (k : ℝ)) * ∑ r : Fin k, probe1 (Ξ r) v j) *
          ((1 / (k : ℝ)) * ∑ s : Fin k, probe1 (Ξ s) v j) =
          (1 / ((k : ℝ) * (k : ℝ))) *
            ∑ r : Fin k, ∑ s : Fin k, probe1 (Ξ r) v j * probe1 (Ξ s) v j := by
      intro j
      have hPull :
          ((1 / (k : ℝ)) * ∑ r : Fin k, probe1 (Ξ r) v j) *
            ((1 / (k : ℝ)) * ∑ s : Fin k, probe1 (Ξ s) v j) =
            (1 / ((k : ℝ) * (k : ℝ))) *
              ((∑ r : Fin k, probe1 (Ξ r) v j) * (∑ s : Fin k, probe1 (Ξ s) v j)) := by ring
      rw [hPull, Finset.sum_mul]
      congr 1
      refine Finset.sum_congr rfl fun r _ ↦ ?_
      rw [Finset.mul_sum]
    simp_rw [h1]
    rw [← Finset.mul_sum]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ ↦ ?_
    rw [Finset.sum_comm]
  simp_rw [hExpand, kexp_mul, kexp_sum]
  have hPair : ∀ r s : Fin k,
      kExp k d (fun Ξ ↦ probe1 (Ξ r) v ⬝ᵥ probe1 (Ξ s) v) =
        if r = s then (d : ℝ) * (v ⬝ᵥ v) else v ⬝ᵥ v := by
    intro r s
    by_cases hrs : r = s
    · subst hrs
      simp only [↓reduceIte]
      rw [kexp_marg r (fun ξ ↦ probe1 ξ v ⬝ᵥ probe1 ξ v), rad_sq]
    · simp only [hrs, ↓reduceIte, dotProduct, kexp_sum]
      refine Finset.sum_congr rfl fun j _ ↦ ?_
      rw [kexp_pair hrs (fun ξ ↦ probe1 ξ v j) (fun ξ ↦ probe1 ξ v j), rad_unbiased]
  simp_rw [hPair]
  have hSumRS :
      ∑ r : Fin k, ∑ s : Fin k, (if r = s then (d : ℝ) * (v ⬝ᵥ v) else v ⬝ᵥ v) =
        ((k : ℝ) * (d : ℝ) + (k : ℝ) * ((k : ℝ) - 1)) * (v ⬝ᵥ v) := by
    have hInner : ∀ r : Fin k,
        ∑ s : Fin k, (if r = s then (d : ℝ) * (v ⬝ᵥ v) else v ⬝ᵥ v) =
          ((d : ℝ) + ((k : ℝ) - 1)) * (v ⬝ᵥ v) := by
      intro r
      have hSplit :
          ∑ s : Fin k, (if r = s then (d : ℝ) * (v ⬝ᵥ v) else v ⬝ᵥ v) =
            (d : ℝ) * (v ⬝ᵥ v) +
              ∑ s ∈ Finset.univ.erase r, v ⬝ᵥ v := by
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ r)]
        simp only [↓reduceIte]
        congr 1
        refine Finset.sum_congr rfl fun s hs ↦ ?_
        have hne : r ≠ s := (Finset.mem_erase.mp hs).1.symm
        simp [hne]
      rw [hSplit, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ r),
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub (Nat.succ_le_of_lt hk),
        Nat.cast_one]
      ring
    simp_rw [hInner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  rw [hSumRS]
  field_simp [hkPos]
  ring

/-- Exact variance of the `k`-probe Rademacher estimator:
`𝔼[‖P_k v - v‖²] = ((d - 1) / k) ‖v‖²`. -/
theorem kprobe_var {k d : ℕ} (hk : 0 < k) (v : Fin d → ℝ) :
    kExp k d (fun Ξ ↦ (probeK Ξ v - v) ⬝ᵥ (probeK Ξ v - v)) =
      (((d : ℝ) - 1) / (k : ℝ)) * (v ⬝ᵥ v) := by
  have hExpand : ∀ Ξ : Fin k → Fin d → Bool,
      (probeK Ξ v - v) ⬝ᵥ (probeK Ξ v - v) =
        probeK Ξ v ⬝ᵥ probeK Ξ v - 2 * (probeK Ξ v ⬝ᵥ v) + (v ⬝ᵥ v) := by
    intro Ξ
    simp only [sub_dotProduct, dotProduct_sub]
    rw [dotProduct_comm v (probeK Ξ v)]
    ring
  have hCross : kExp k d (fun Ξ ↦ probeK Ξ v ⬝ᵥ v) = v ⬝ᵥ v := by
    simp only [dotProduct, kexp_sum]
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    have hComm : (fun Ξ : Fin k → Fin d → Bool ↦ probeK Ξ v j * v j) =
        fun Ξ : Fin k → Fin d → Bool ↦ v j * probeK Ξ v j := by
      funext Ξ; ring
    rw [hComm, kexp_mul, kprobe_unbiased hk]
  have hRewrite : ∀ Ξ : Fin k → Fin d → Bool,
      (probeK Ξ v - v) ⬝ᵥ (probeK Ξ v - v) =
        (probeK Ξ v ⬝ᵥ probeK Ξ v - 2 * (probeK Ξ v ⬝ᵥ v)) - (-(v ⬝ᵥ v)) := by
    intro Ξ
    rw [hExpand]
    ring
  simp_rw [hRewrite, kexp_sub, kexp_mul, kexp_const, kprobe_sq hk, hCross]
  ring

/-- Uniform expectation over `L` independent layers of `k`-probe Rademacher vectors. -/
def lExp (L k d : ℕ) (F : (Fin L → Fin k → Fin d → Bool) → ℝ) : ℝ :=
  (1 / (((2 : ℝ) ^ d) ^ k) ^ L) * ∑ ΞL : Fin L → Fin k → Fin d → Bool, F ΞL

/-- Exact `L`-layer backward pullback `J₀ᵀ (J₁ᵀ (... (J_{L-1}ᵀ r)))`. -/
def exactPull {d : ℕ} :
    ∀ {L : ℕ}, (Fin L → Matrix (Fin d) (Fin d) ℝ) → (Fin d → ℝ) → (Fin d → ℝ)
  | 0, _, r => r
  | _ + 1, J, r => (J 0)ᵀ *ᵥ exactPull (fun i ↦ J i.succ) r

/-- Chained `L`-layer forward-probe pullback `P_{k,0} J₀ᵀ (P_{k,1} J₁ᵀ (...))`. -/
def chainEst {k d : ℕ} :
    ∀ {L : ℕ}, (Fin L → Matrix (Fin d) (Fin d) ℝ) →
      (Fin L → Fin k → Fin d → Bool) → (Fin d → ℝ) → (Fin d → ℝ)
  | 0, _, _, r => r
  | _ + 1, J, ΞL, r =>
      probeK (ΞL 0) ((J 0)ᵀ *ᵥ chainEst (fun i ↦ J i.succ) (fun i ↦ ΞL i.succ) r)

private lemma lexp_succ {L k d : ℕ} (F : (Fin (L + 1) → Fin k → Fin d → Bool) → ℝ) :
    lExp (L + 1) k d F =
      lExp L k d (fun rest ↦ kExp k d (fun head ↦ F (Fin.cons head rest))) := by
  unfold lExp kExp
  let e : (Fin (L + 1) → Fin k → Fin d → Bool) ≃
      (Fin k → Fin d → Bool) × (Fin L → Fin k → Fin d → Bool) :=
    (Fin.consEquiv (fun _ : Fin (L + 1) ↦ Fin k → Fin d → Bool)).symm
  have hSum : ∑ ΞL : Fin (L + 1) → Fin k → Fin d → Bool, F ΞL =
      ∑ rest : Fin L → Fin k → Fin d → Bool,
        ∑ head : Fin k → Fin d → Bool, F (Fin.cons head rest) := by
    rw [Fintype.sum_equiv e _
      (fun p ↦ F (Fin.cons p.1 p.2))
      (fun ΞL ↦ by simp [e])]
    rw [Fintype.sum_prod_type_right]
  rw [hSum, ← Finset.mul_sum]
  have hPow : (((2 : ℝ) ^ d) ^ k) ^ (L + 1) =
      (((2 : ℝ) ^ d) ^ k) ^ L * ((2 : ℝ) ^ d) ^ k := pow_succ _ L
  rw [hPow]
  ring

private lemma lexp_sum {ι : Type*} (s : Finset ι) (L k d : ℕ)
    (F : ι → (Fin L → Fin k → Fin d → Bool) → ℝ) :
    lExp L k d (fun ΞL ↦ ∑ i ∈ s, F i ΞL) = ∑ i ∈ s, lExp L k d (F i) := by
  unfold lExp
  rw [Finset.sum_comm, Finset.mul_sum]

private lemma lexp_mul (L k d : ℕ) (c : ℝ) (F : (Fin L → Fin k → Fin d → Bool) → ℝ) :
    lExp L k d (fun ΞL ↦ c * F ΞL) = c * lExp L k d F := by
  unfold lExp
  rw [← Finset.mul_sum]
  ring

/-- Exact unbiasedness of chained `L`-layer forward Rademacher probes for arbitrary matrices `J`. -/
theorem depth_unbiased {L k d : ℕ} (hk : 0 < k)
    (J : Fin L → Matrix (Fin d) (Fin d) ℝ) (r : Fin d → ℝ) (j : Fin d) :
    lExp L k d (fun ΞL ↦ chainEst J ΞL r j) = exactPull J r j := by
  induction L generalizing j with
  | zero =>
    unfold lExp chainEst exactPull
    rw [pow_zero, div_one, one_mul, Fintype.sum_unique]
  | succ L ih =>
    rw [lexp_succ]
    simp only [chainEst, Fin.cons_zero, Fin.cons_succ]
    have hInner : ∀ rest : Fin L → Fin k → Fin d → Bool,
        kExp k d (fun head ↦
          probeK head ((J 0)ᵀ *ᵥ chainEst (fun i ↦ J i.succ) rest r) j) =
          ((J 0)ᵀ *ᵥ chainEst (fun i ↦ J i.succ) rest r) j := by
      intro rest
      exact kprobe_unbiased hk _ j
    simp_rw [hInner]
    simp only [Matrix.mulVec, dotProduct, lexp_sum, lexp_mul, ih]
    rfl

/-- Exact depth-variance explosion law: for `L` orthogonal (norm-preserving) opaque layers probed
by `k` independent Rademacher activation probes per layer, the exact second moment is
`(1 + (d - 1) / k)^L ‖r‖²`. -/
theorem depth_var {L k d : ℕ} (hk : 0 < k)
    (J : Fin L → Matrix (Fin d) (Fin d) ℝ)
    (hOrth : ∀ (ℓ : Fin L) (u : Fin d → ℝ), ((J ℓ)ᵀ *ᵥ u) ⬝ᵥ ((J ℓ)ᵀ *ᵥ u) = u ⬝ᵥ u)
    (r : Fin d → ℝ) :
    lExp L k d (fun ΞL ↦ chainEst J ΞL r ⬝ᵥ chainEst J ΞL r) =
      (1 + ((d : ℝ) - 1) / (k : ℝ)) ^ L * (r ⬝ᵥ r) := by
  induction L with
  | zero =>
    unfold lExp chainEst
    rw [pow_zero, pow_zero, div_one, one_mul, one_mul, Fintype.sum_unique]
  | succ L ih =>
    rw [lexp_succ]
    simp only [chainEst, Fin.cons_zero, Fin.cons_succ]
    have hInner : ∀ rest : Fin L → Fin k → Fin d → Bool,
        kExp k d (fun head ↦
          probeK head ((J 0)ᵀ *ᵥ chainEst (fun i ↦ J i.succ) rest r) ⬝ᵥ
            probeK head ((J 0)ᵀ *ᵥ chainEst (fun i ↦ J i.succ) rest r)) =
          (1 + ((d : ℝ) - 1) / (k : ℝ)) *
            (chainEst (fun i ↦ J i.succ) rest r ⬝ᵥ chainEst (fun i ↦ J i.succ) rest r) := by
      intro rest
      rw [kprobe_sq hk, hOrth 0]
    simp_rw [hInner, lexp_mul]
    rw [ih (fun i ↦ J i.succ) (fun i u ↦ hOrth i.succ u), pow_succ']
    ring

/-- Quantitative probe-count lower bound: keeping relative variance
`(1 + (d - 1) / k)^L - 1 ≤ C` across depth `L` forces `((d - 1) * L) ≤ C * k`,
i.e., `k = Ω(d L)` probes per layer unless depth is decoupled. -/
theorem depth_lower {L k d : ℕ} (hk : 0 < k) (hd : 1 ≤ d) {C : ℝ}
    (hVar : (1 + ((d : ℝ) - 1) / (k : ℝ)) ^ L - 1 ≤ C) :
    ((d : ℝ) - 1) * (L : ℝ) ≤ C * (k : ℝ) := by
  have hkPos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hxNN : 0 ≤ ((d : ℝ) - 1) / (k : ℝ) := by
    have hd1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
    have hnum : 0 ≤ (d : ℝ) - 1 := sub_nonneg.mpr hd1
    exact div_nonneg hnum hkPos.le
  have hBern : 1 + (L : ℝ) * (((d : ℝ) - 1) / (k : ℝ)) ≤
      (1 + ((d : ℝ) - 1) / (k : ℝ)) ^ L := by
    have h := one_add_mul_le_pow (by linarith : (-2 : ℝ) ≤ ((d : ℝ) - 1) / (k : ℝ)) L
    linarith
  have hLe : (L : ℝ) * (((d : ℝ) - 1) / (k : ℝ)) ≤ C := by linarith
  have hMul := mul_le_mul_of_nonneg_right hLe hkPos.le
  have hLhs : (L : ℝ) * (((d : ℝ) - 1) / (k : ℝ)) * (k : ℝ) = ((d : ℝ) - 1) * (L : ℝ) := by
    field_simp [hkPos.ne']
  linarith

/-- Explicit exponential separation witness (`d = 2, k = 1`): chaining a single Rademacher probe
across `L` layers inflates second moment by exactly `2^L` vs. `2` at decoupled depth `L = 1`. -/
theorem depth_gap (L : ℕ) :
    (1 + ((2 : ℝ) - 1) / (1 : ℝ)) ^ L = (2 : ℝ) ^ L := by
  norm_num

/-! ### 2. Exact Jacobian Non-Stationarity Obstruction for Global Linear Pullbacks -/

/-- Probability-weighted mean Jacobian `J̄ = ∑_ω p(ω) J(ω)`. -/
def jacMean {Ω : Type*} [Fintype Ω] {m n : ℕ}
    (p : Ω → ℝ) (J : Ω → Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  ∑ ω : Ω, p ω • J ω

private lemma jac_mul {Ω : Type*} [Fintype Ω] {m n : ℕ}
    (p : Ω → ℝ) (J : Ω → Matrix (Fin m) (Fin n) ℝ) (r : Fin m → ℝ) (j : Fin n) :
    ((jacMean p J)ᵀ *ᵥ r) j = ∑ ω : Ω, p ω * ((J ω)ᵀ *ᵥ r) j := by
  simp only [jacMean, Matrix.transpose_sum, Matrix.transpose_smul, Matrix.mulVec, dotProduct,
    Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun ω _ ↦ Finset.sum_congr rfl fun i _ ↦ ?_
  ring

/-- Exact alignment collapse: for ANY fixed matrix `G`, expected descent alignment against a
state-dependent Jacobian `J(ω)` depends ONLY on the mean Jacobian `J̄`. -/
theorem jac_align {Ω : Type*} [Fintype Ω] {m n : ℕ}
    (p : Ω → ℝ) (J : Ω → Matrix (Fin m) (Fin n) ℝ) (G : Matrix (Fin n) (Fin m) ℝ)
    (r : Fin m → ℝ) :
    ∑ ω : Ω, p ω * (((J ω)ᵀ *ᵥ r) ⬝ᵥ (G *ᵥ r)) = ((jacMean p J)ᵀ *ᵥ r) ⬝ᵥ (G *ᵥ r) := by
  simp only [dotProduct, jac_mul, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun ω _ ↦ Finset.sum_congr rfl fun j _ ↦ ?_
  ring

/-- Exact Pythagorean error floor for any fixed linear pullback `G`:
`𝔼[‖J(ω)ᵀ r - G r‖²] = ‖J̄ᵀ r - G r‖² + 𝔼[‖(J(ω) - J̄)ᵀ r‖²]`. -/
theorem jac_floor {Ω : Type*} [Fintype Ω] {m n : ℕ}
    (p : Ω → ℝ) (hp : ∑ ω : Ω, p ω = 1)
    (J : Ω → Matrix (Fin m) (Fin n) ℝ) (G : Matrix (Fin n) (Fin m) ℝ)
    (r : Fin m → ℝ) :
    ∑ ω : Ω, p ω * (((J ω)ᵀ *ᵥ r - G *ᵥ r) ⬝ᵥ ((J ω)ᵀ *ᵥ r - G *ᵥ r)) =
      (((jacMean p J)ᵀ *ᵥ r - G *ᵥ r) ⬝ᵥ ((jacMean p J)ᵀ *ᵥ r - G *ᵥ r)) +
        ∑ ω : Ω, p ω * (((J ω - jacMean p J)ᵀ *ᵥ r) ⬝ᵥ ((J ω - jacMean p J)ᵀ *ᵥ r)) := by
  set b : Fin n → ℝ := (jacMean p J)ᵀ *ᵥ r - G *ᵥ r
  have hDecomp : ∀ ω : Ω,
      (J ω)ᵀ *ᵥ r - G *ᵥ r = ((J ω - jacMean p J)ᵀ *ᵥ r) + b := by
    intro ω
    funext j
    simp only [b, Pi.add_apply, Pi.sub_apply, Matrix.transpose_sub, Matrix.sub_mulVec]
    ring
  have hCross : ∑ ω : Ω, p ω * (((J ω - jacMean p J)ᵀ *ᵥ r) ⬝ᵥ b) = 0 := by
    have hZeroCoord : ∀ j : Fin n,
        ∑ ω : Ω, p ω * ((J ω - jacMean p J)ᵀ *ᵥ r) j = 0 := by
      intro j
      have hSub : ∀ ω : Ω,
          p ω * ((J ω - jacMean p J)ᵀ *ᵥ r) j =
            p ω * ((J ω)ᵀ *ᵥ r) j - p ω * ((jacMean p J)ᵀ *ᵥ r) j := by
        intro ω
        simp only [Matrix.transpose_sub, Matrix.sub_mulVec, Pi.sub_apply]
        ring
      simp_rw [hSub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp, one_mul, jac_mul,
        sub_self]
    simp only [dotProduct, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun j _ ↦ ?_
    have hFac :
        ∑ ω : Ω, p ω * (((J ω - jacMean p J)ᵀ *ᵥ r) j * b j) =
          (∑ ω : Ω, p ω * ((J ω - jacMean p J)ᵀ *ᵥ r) j) * b j := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun ω _ ↦ ?_
      ring
    rw [hFac, hZeroCoord j, zero_mul]
  have hExpand : ∀ ω : Ω,
      p ω * (((J ω)ᵀ *ᵥ r - G *ᵥ r) ⬝ᵥ ((J ω)ᵀ *ᵥ r - G *ᵥ r)) =
        p ω * (b ⬝ᵥ b) +
          2 * (p ω * (((J ω - jacMean p J)ᵀ *ᵥ r) ⬝ᵥ b)) +
            p ω * (((J ω - jacMean p J)ᵀ *ᵥ r) ⬝ᵥ ((J ω - jacMean p J)ᵀ *ᵥ r)) := by
    intro ω
    rw [hDecomp ω]
    simp only [add_dotProduct, dotProduct_add]
    rw [dotProduct_comm b ((J ω - jacMean p J)ᵀ *ᵥ r)]
    ring
  simp_rw [hExpand, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hp, one_mul,
    hCross, mul_zero, add_zero]

/-- Irreducible MSE floor corollary: every fixed linear pullback `G` suffers at least the
non-stationarity variance `𝔼[‖(J(ω) - J̄)ᵀ r‖²]`. -/
theorem jac_min {Ω : Type*} [Fintype Ω] {m n : ℕ}
    (p : Ω → ℝ) (hp : ∑ ω : Ω, p ω = 1)
    (J : Ω → Matrix (Fin m) (Fin n) ℝ) (G : Matrix (Fin n) (Fin m) ℝ)
    (r : Fin m → ℝ) :
    ∑ ω : Ω, p ω * (((J ω - jacMean p J)ᵀ *ᵥ r) ⬝ᵥ ((J ω - jacMean p J)ᵀ *ᵥ r)) ≤
      ∑ ω : Ω, p ω * (((J ω)ᵀ *ᵥ r - G *ᵥ r) ⬝ᵥ ((J ω)ᵀ *ᵥ r - G *ᵥ r)) := by
  rw [jac_floor p hp J G r]
  have hNN : 0 ≤ (((jacMean p J)ᵀ *ᵥ r - G *ᵥ r) ⬝ᵥ ((jacMean p J)ᵀ *ᵥ r - G *ᵥ r)) :=
    Finset.sum_nonneg fun i _ ↦ mul_self_nonneg _
  linarith

/-- Explicit Gate 2 counterexample (`gate_blind`): on a balanced multiplicative gate
`J(b) = sgn(b) · I` (`b ∈ Bool` uniform), EVERY state-independent matrix `G` gets identically
zero expected descent alignment while the true gradient energy equals `‖r‖²`. -/
theorem gate_blind {d : ℕ} (G : Matrix (Fin d) (Fin d) ℝ) (r : Fin d → ℝ) :
    let p : Bool → ℝ := fun _ ↦ (1 : ℝ) / 2
    let J : Bool → Matrix (Fin d) (Fin d) ℝ := fun b ↦ sgn b • (1 : Matrix (Fin d) (Fin d) ℝ)
    (∑ b : Bool, p b * (((J b)ᵀ *ᵥ r) ⬝ᵥ (G *ᵥ r)) = 0) ∧
      (∑ b : Bool, p b * (((J b)ᵀ *ᵥ r) ⬝ᵥ ((J b)ᵀ *ᵥ r)) = r ⬝ᵥ r) := by
  intro p J
  have hMean : jacMean p J = 0 := by
    unfold jacMean
    ext i j
    simp [p, J, sgn]
  constructor
  · rw [jac_align, hMean, Matrix.transpose_zero, Matrix.zero_mulVec, zero_dotProduct]
  · have hSmul : ∀ c : ℝ,
        ((c • (1 : Matrix (Fin d) (Fin d) ℝ))ᵀ *ᵥ r) = c • r := by
      intro c
      rw [Matrix.transpose_smul, Matrix.transpose_one, Matrix.smul_mulVec, Matrix.one_mulVec]
    simp only [Fintype.sum_bool, p, J, hSmul, sgn, ↓reduceIte, Bool.false_eq_true, one_smul,
      neg_smul, neg_dotProduct, dotProduct_neg, neg_neg]
    ring

/-! ### 3. Exact Causal Suffix-Perturbation Unbiasedness and Horizon-Variance Law -/

/-- Uniform expectation over `T` independent per-token Rademacher vectors in `{-1, 1}^m`. -/
def seqExp (T m : ℕ) (F : (Fin T → Fin m → Bool) → ℝ) : ℝ :=
  kExp T m F

/-- Perturbed forward response `Δy_t = ∑_s J_{t,s} ξ_s` of any causal sequence operator. -/
def causDy {T d m : ℕ} (J : Fin T → Fin T → Matrix (Fin d) (Fin m) ℝ)
    (Ξ : Fin T → Fin m → Bool) (t : Fin T) : Fin d → ℝ :=
  ∑ s : Fin T, (J t s) *ᵥ (fun j ↦ sgn (Ξ s j))

/-- Windowed causal estimator `ĝ_s(S) = (∑_{t ∈ S} ⟨Δy_t, r_t⟩) ξ_s` for any index subset `S`. -/
def winEst {T d m : ℕ} (J : Fin T → Fin T → Matrix (Fin d) (Fin m) ℝ)
    (r : Fin T → Fin d → ℝ) (S : Finset (Fin T))
    (Ξ : Fin T → Fin m → Bool) (s : Fin T) : Fin m → ℝ :=
  fun j ↦ (∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) * sgn (Ξ s j)

/-- Full causal suffix estimator (`S = {t | s ≤ t}`). -/
def causEst {T d m : ℕ} (J : Fin T → Fin T → Matrix (Fin d) (Fin m) ℝ)
    (r : Fin T → Fin d → ℝ) (Ξ : Fin T → Fin m → Bool) (s : Fin T) : Fin m → ℝ :=
  winEst J r (Finset.univ.filter fun t : Fin T ↦ s ≤ t) Ξ s

private lemma seq_cov {T m : ℕ} (s s' : Fin T) (j j' : Fin m) :
    seqExp T m (fun Ξ ↦ sgn (Ξ s j) * sgn (Ξ s' j')) =
      if s = s' ∧ j = j' then 1 else 0 := by
  unfold seqExp
  by_cases hss : s = s'
  · subst hss
    simp only [true_and]
    rw [kexp_marg s (fun ξ ↦ sgn (ξ j) * sgn (ξ j')), rad_cov]
  · simp only [hss, false_and, ↓reduceIte]
    rw [kexp_pair hss (fun ξ ↦ sgn (ξ j)) (fun ξ ↦ sgn (ξ j'))]
    have hZero : radExp m (fun ξ ↦ sgn (ξ j)) = 0 := by
      unfold radExp
      have hS : ∑ ξ : Fin m → Bool, sgn (ξ j) = 0 := by
        let σ : (Fin m → Bool) → (Fin m → Bool) := fun ξ l ↦ if l = j then !ξ j else ξ l
        refine sum_neg σ ?_ _ ?_
        · intro ξ; funext l
          by_cases h : l = j
          · subst h; simp [σ]
          · simp [σ, h]
        · intro ξ; simp [σ, sgn_not]
      rw [hS, mul_zero]
    rw [hZero, zero_mul]

private lemma caus_dot {T d m : ℕ} (J : Fin T → Fin T → Matrix (Fin d) (Fin m) ℝ)
    (r : Fin T → Fin d → ℝ) (Ξ : Fin T → Fin m → Bool) (t : Fin T) :
    causDy J Ξ t ⬝ᵥ r t =
      ∑ s' : Fin T, ∑ j' : Fin m, ((J t s')ᵀ *ᵥ r t) j' * sgn (Ξ s' j') := by
  unfold causDy
  rw [sum_dotProduct]
  refine Finset.sum_congr rfl fun s' _ ↦ ?_
  have hAdj : ((J t s') *ᵥ (fun j' ↦ sgn (Ξ s' j'))) ⬝ᵥ r t =
      ((J t s')ᵀ *ᵥ r t) ⬝ᵥ (fun j' ↦ sgn (Ξ s' j')) := by
    rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]
  rw [hAdj]
  rfl

/-- Exact unbiasedness of the windowed causal estimator over any subset `S` (exact expectation
equals `∑_{t ∈ S} J_{t,s}ᵀ r_t`, isolating tail bias outside `S`). -/
theorem win_unbiased {T d m : ℕ} (J : Fin T → Fin T → Matrix (Fin d) (Fin m) ℝ)
    (r : Fin T → Fin d → ℝ) (S : Finset (Fin T)) (s : Fin T) (j : Fin m) :
    seqExp T m (fun Ξ ↦ winEst J r S Ξ s j) =
      (∑ t ∈ S, (J t s)ᵀ *ᵥ r t) j := by
  have hExpand : ∀ Ξ : Fin T → Fin m → Bool,
      winEst J r S Ξ s j =
        ∑ t ∈ S, ∑ s' : Fin T, ∑ j' : Fin m,
          ((J t s')ᵀ *ᵥ r t) j' * (sgn (Ξ s' j') * sgn (Ξ s j)) := by
    intro Ξ
    unfold winEst
    simp_rw [caus_dot, Finset.sum_mul]
    refine Finset.sum_congr rfl fun t _ ↦ Finset.sum_congr rfl fun s' _ ↦
      Finset.sum_congr rfl fun j' _ ↦ ?_
    ring
  simp_rw [hExpand]
  unfold seqExp
  simp_rw [kexp_sum, kexp_mul]
  have hCov : ∀ s' j', kExp T m (fun Ξ ↦ sgn (Ξ s' j') * sgn (Ξ s j)) =
      if s' = s ∧ j' = j then 1 else 0 := fun s' j' ↦ seq_cov s' s j' j
  simp_rw [hCov]
  simp only [Finset.sum_apply]
  refine Finset.sum_congr rfl fun t _ ↦ ?_
  rw [Finset.sum_eq_single s]
  · simp
  · intro s' _ hs'
    simp [hs']
  · intro hs
    exact (hs (Finset.mem_univ s)).elim

/-- Exact unbiasedness of the `O(T)` causal suffix estimator for any opaque causal sequence
operator (`J t s = 0` for `t < s`): recovers the full cross-token pullback `∑_{t ≥ s} J_{t,s}ᵀ r_t`
with zero bias and zero architecture knowledge. -/
theorem caus_unbiased {T d m : ℕ} (J : Fin T → Fin T → Matrix (Fin d) (Fin m) ℝ)
    (hCaus : ∀ t s : Fin T, t < s → J t s = 0)
    (r : Fin T → Fin d → ℝ) (s : Fin T) (j : Fin m) :
    seqExp T m (fun Ξ ↦ causEst J r Ξ s j) = (∑ t : Fin T, (J t s)ᵀ *ᵥ r t) j := by
  unfold causEst
  rw [win_unbiased]
  simp only [Finset.sum_apply]
  refine Finset.sum_subset (Finset.filter_subset _ _) fun t _ ht ↦ ?_
  have hlt : t < s := by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_le] at ht
    exact ht
  rw [hCaus t s hlt, Matrix.transpose_zero, Matrix.zero_mulVec, Pi.zero_apply]

/-- Exact second moment of the windowed causal estimator:
`𝔼[‖ĝ_s(S)‖²] = m ∑_{s'} ‖∑_{t ∈ S} J_{t,s'}ᵀ r_t‖²`. -/
theorem win_var {T d m : ℕ} (J : Fin T → Fin T → Matrix (Fin d) (Fin m) ℝ)
    (r : Fin T → Fin d → ℝ) (S : Finset (Fin T)) (s : Fin T) :
    seqExp T m (fun Ξ ↦ winEst J r S Ξ s ⬝ᵥ winEst J r S Ξ s) =
      (m : ℝ) * ∑ s' : Fin T,
        (∑ t ∈ S, (J t s')ᵀ *ᵥ r t) ⬝ᵥ (∑ t ∈ S, (J t s')ᵀ *ᵥ r t) := by
  set g : Fin T → Fin m → ℝ := fun s' ↦ ∑ t ∈ S, (J t s')ᵀ *ᵥ r t
  have hScalar : ∀ Ξ : Fin T → Fin m → Bool,
      ∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t =
        ∑ s' : Fin T, ∑ j' : Fin m, g s' j' * sgn (Ξ s' j') := by
    intro Ξ
    simp_rw [caus_dot]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s' _ ↦ ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j' _ ↦ ?_
    simp only [g, Finset.sum_apply, Finset.sum_mul]
  have hNorm : ∀ Ξ : Fin T → Fin m → Bool,
      winEst J r S Ξ s ⬝ᵥ winEst J r S Ξ s =
        (m : ℝ) *
          ∑ s1 : Fin T, ∑ j1 : Fin m, ∑ s2 : Fin T, ∑ j2 : Fin m,
            (g s1 j1 * g s2 j2) * (sgn (Ξ s1 j1) * sgn (Ξ s2 j2)) := by
    intro Ξ
    change ∑ j : Fin m, winEst J r S Ξ s j * winEst J r S Ξ s j = _
    simp only [winEst]
    have hTerm : ∀ j : Fin m,
        ((∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) * sgn (Ξ s j)) *
          ((∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) * sgn (Ξ s j)) =
          (∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) * (∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) := by
      intro j
      calc
        ((∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) * sgn (Ξ s j)) *
            ((∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) * sgn (Ξ s j))
            = (∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) * (∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) *
                (sgn (Ξ s j) * sgn (Ξ s j)) := by ring
        _ = (∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) * (∑ t ∈ S, causDy J Ξ t ⬝ᵥ r t) := by
              rw [sgn_sq, mul_one]
    simp_rw [hTerm]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hScalar Ξ]
    congr 1
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun s1 _ ↦ ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j1 _ ↦ ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun s2 _ ↦ ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j2 _ ↦ ?_
    ring
  simp_rw [hNorm]
  unfold seqExp
  simp_rw [kexp_mul, kexp_sum, kexp_mul]
  have hCov : ∀ s1 j1 s2 j2, kExp T m (fun Ξ ↦ sgn (Ξ s1 j1) * sgn (Ξ s2 j2)) =
      if s1 = s2 ∧ j1 = j2 then 1 else 0 := fun s1 j1 s2 j2 ↦ seq_cov s1 s2 j1 j2
  simp_rw [hCov]
  congr 1
  refine Finset.sum_congr rfl fun s1 _ ↦ ?_
  simp only [dotProduct]
  refine Finset.sum_congr rfl fun j1 _ ↦ ?_
  rw [Finset.sum_eq_single s1]
  · simp [g]
  · intro s2 _ hs2
    simp [Ne.symm hs2]
  · intro hs1
    exact (hs1 (Finset.mem_univ s1)).elim

/-- Exact horizon-variance law for the full causal suffix estimator: for any causal sequence
operator (`J t s' = 0` for `t < s'`), the second moment splits across all positions `s'` as
`m ∑_{s'} ‖∑_{t ≥ max(s, s')} J_{t,s'}ᵀ r_t‖²`. -/
theorem caus_var {T d m : ℕ} (J : Fin T → Fin T → Matrix (Fin d) (Fin m) ℝ)
    (hCaus : ∀ t s : Fin T, t < s → J t s = 0)
    (r : Fin T → Fin d → ℝ) (s : Fin T) :
    seqExp T m (fun Ξ ↦ causEst J r Ξ s ⬝ᵥ causEst J r Ξ s) =
      (m : ℝ) * ∑ s' : Fin T,
        let gs := ∑ t ∈ Finset.univ.filter (fun t : Fin T ↦ s ≤ t ∧ s' ≤ t), (J t s')ᵀ *ᵥ r t
        gs ⬝ᵥ gs := by
  unfold causEst
  rw [win_var]
  congr 1
  refine Finset.sum_congr rfl fun s' _ ↦ ?_
  have hEq : ∑ t ∈ Finset.univ.filter (fun t : Fin T ↦ s ≤ t), (J t s')ᵀ *ᵥ r t =
      ∑ t ∈ Finset.univ.filter (fun t : Fin T ↦ s ≤ t ∧ s' ≤ t), (J t s')ᵀ *ᵥ r t := by
    symm
    refine Finset.sum_subset ?_ fun t ht hNot ↦ ?_
    · intro t ht
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht ⊢
      exact ht.1
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht hNot
      have hlt : t < s' := by
        by_contra hge
        exact hNot ⟨ht, not_lt.mp hge⟩
      rw [hCaus t s' hlt, Matrix.transpose_zero, Matrix.zero_mulVec]
  rw [hEq]

/-! ### 4. Exact Depth-1 Batch-Averaged Variance and Separation over Weight-Space ZO -/

/-- Uniform expectation over `T` independent tokens, each drawing `k` Rademacher probes in `ℝ^d`. -/
def batchExp (T k d : ℕ) (F : (Fin T → Fin k → Fin d → Bool) → ℝ) : ℝ :=
  lExp T k d F

/-- Exact mini-batch linear-layer gradient `G⋆ = (1/T) ∑_t x_t g_tᵀ`. -/
def batchExact {T p d : ℕ} (x : Fin T → Fin p → ℝ) (g : Fin T → Fin d → ℝ) :
    Matrix (Fin p) (Fin d) ℝ :=
  Matrix.of fun a b ↦ (1 / (T : ℝ)) * ∑ t : Fin T, x t a * g t b

/-- Forward-only depth-1 activation-probe gradient estimator `Ĝ = (1/T) ∑_t x_t (P_k g_t)ᵀ`. -/
def batchEst {T k p d : ℕ} (x : Fin T → Fin p → ℝ) (g : Fin T → Fin d → ℝ)
    (Ξ : Fin T → Fin k → Fin d → Bool) : Matrix (Fin p) (Fin d) ℝ :=
  Matrix.of fun a b ↦ (1 / (T : ℝ)) * ∑ t : Fin T, x t a * probeK (Ξ t) (g t) b

private lemma bexp_marg {T k d : ℕ} (t : Fin T) (f : (Fin k → Fin d → Bool) → ℝ) :
    batchExp T k d (fun Ξ ↦ f (Ξ t)) = kExp k d f := by
  classical
  let e := Equiv.piSplitAt t (fun _ : Fin T ↦ Fin k → Fin d → Bool)
  unfold batchExp lExp kExp
  have hSum : ∑ Ξ : Fin T → Fin k → Fin d → Bool, f (Ξ t) =
      ∑ p : (Fin k → Fin d → Bool) × (({a : Fin T // a ≠ t}) → (Fin k → Fin d → Bool)), f p.1 :=
    Fintype.sum_equiv e _ _ fun _ ↦ rfl
  rw [hSum, Fintype.sum_prod_type]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, nsmul_eq_mul]
  rw [← Finset.mul_sum]
  have hCard : Fintype.card {a : Fin T // a ≠ t} = T - 1 := by
    rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
  rw [hCard, Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat]
  have hT : 1 ≤ T := Nat.succ_le_of_lt t.pos
  have hPow : (((2 : ℝ) ^ d) ^ k) ^ T = (((2 : ℝ) ^ d) ^ k) * (((2 : ℝ) ^ d) ^ k) ^ (T - 1) := by
    rw [← pow_succ', Nat.sub_add_cancel hT]
  have hPos : ((2 : ℝ) ^ d) ^ k ≠ 0 := by positivity
  have hPosR : (((2 : ℝ) ^ d) ^ k) ^ (T - 1) ≠ 0 := by positivity
  rw [hPow]
  field_simp [hPos, hPosR]

private lemma bexp_pair {T k d : ℕ} {t1 t2 : Fin T} (hne : t1 ≠ t2)
    (f g : (Fin k → Fin d → Bool) → ℝ) :
    batchExp T k d (fun Ξ ↦ f (Ξ t1) * g (Ξ t2)) = kExp k d f * kExp k d g := by
  classical
  let e1 := Equiv.piSplitAt t1 (fun _ : Fin T ↦ Fin k → Fin d → Bool)
  let t2' : {a : Fin T // a ≠ t1} := ⟨t2, hne.symm⟩
  let e2 := Equiv.piSplitAt t2' (fun _ : {a : Fin T // a ≠ t1} ↦ Fin k → Fin d → Bool)
  let e := e1.trans (Equiv.prodCongr (Equiv.refl _) e2)
  unfold batchExp lExp kExp
  have hSum : ∑ Ξ : Fin T → Fin k → Fin d → Bool, f (Ξ t1) * g (Ξ t2) =
      ∑ p : (Fin k → Fin d → Bool) × ((Fin k → Fin d → Bool) ×
        ({b : {a : Fin T // a ≠ t1} // b ≠ t2'} → (Fin k → Fin d → Bool))),
        f p.1 * g p.2.1 := Fintype.sum_equiv e _ _ fun _ ↦ rfl
  rw [hSum, Fintype.sum_prod_type]
  simp_rw [Fintype.sum_prod_type, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
    Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul]
  have hCard1 : Fintype.card {a : Fin T // a ≠ t1} = T - 1 := by
    rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
  have hCard : Fintype.card {b : {a : Fin T // a ≠ t1} // b ≠ t2'} = T - 2 := by
    rw [Fintype.card_subtype_compl, hCard1, Fintype.card_unique, Nat.sub_sub]
  rw [hCard, Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat]
  have hFactor :
      ∑ u : Fin k → Fin d → Bool, ∑ v : Fin k → Fin d → Bool,
          (((2 : ℝ) ^ d) ^ k) ^ (T - 2) * (f u * g v) =
        (((2 : ℝ) ^ d) ^ k) ^ (T - 2) *
          ((∑ u : Fin k → Fin d → Bool, f u) * (∑ v : Fin k → Fin d → Bool, g v)) := by
    rw [Finset.sum_mul]
    simp_rw [Finset.mul_sum]
  rw [hFactor]
  have hT2 : 2 ≤ T := by
    have hlt : 1 < Fintype.card (Fin T) := Fintype.one_lt_card_iff.mpr ⟨t1, t2, hne⟩
    rw [Fintype.card_fin] at hlt
    omega
  have hPow : (((2 : ℝ) ^ d) ^ k) ^ T =
      (((2 : ℝ) ^ d) ^ k) * (((2 : ℝ) ^ d) ^ k) * (((2 : ℝ) ^ d) ^ k) ^ (T - 2) := by
    have hEq : T = 2 + (T - 2) := by omega
    conv_lhs => rw [hEq, pow_add, sq]
  have hPos : ((2 : ℝ) ^ d) ^ k ≠ 0 := by positivity
  have hPosR : (((2 : ℝ) ^ d) ^ k) ^ (T - 2) ≠ 0 := by positivity
  rw [hPow]
  field_simp [hPos, hPosR]

/-- Exact unbiasedness of the depth-1 batch-averaged activation-probe gradient estimator
(holds even for arbitrary nonlinear/gated layers where `J̄ = 0`). -/
theorem batch_unbiased {T k p d : ℕ} (hk : 0 < k)
    (x : Fin T → Fin p → ℝ) (g : Fin T → Fin d → ℝ) (a : Fin p) (b : Fin d) :
    batchExp T k d (fun Ξ ↦ batchEst x g Ξ a b) = batchExact x g a b := by
  simp only [batchEst, batchExact, Matrix.of_apply]
  unfold batchExp
  rw [lexp_mul, lexp_sum]
  congr 1
  refine Finset.sum_congr rfl fun t _ ↦ ?_
  rw [lexp_mul]
  congr 1
  exact (bexp_marg t (fun ξ ↦ probeK ξ (g t) b)).trans (kprobe_unbiased hk (g t) b)

/-- Exact Frobenius variance law for depth-1 batch-averaged activation probes:
`𝔼[‖Ĝ - G⋆‖_F²] = ((d - 1) / (k T²)) ∑_t ‖x_t‖² ‖g_t‖²`. -/
theorem batch_var {T k p d : ℕ} (hk : 0 < k)
    (x : Fin T → Fin p → ℝ) (g : Fin T → Fin d → ℝ) :
    batchExp T k d (fun Ξ ↦
      ∑ a : Fin p, ∑ b : Fin d, (batchEst x g Ξ a b - batchExact x g a b) ^ 2) =
      (((d : ℝ) - 1) / ((k : ℝ) * (T : ℝ) ^ 2)) *
        ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t) := by
  let err : (Fin T → Fin k → Fin d → Bool) → Fin T → Fin d → ℝ :=
    fun Ξ t ↦ probeK (Ξ t) (g t) - g t
  have hDiff : ∀ (Ξ : Fin T → Fin k → Fin d → Bool) (a : Fin p) (b : Fin d),
      (batchEst x g Ξ a b - batchExact x g a b) ^ 2 =
        (1 / (T : ℝ) ^ 2) *
          ∑ t1 : Fin T, ∑ t2 : Fin T,
            (x t1 a * x t2 a) * (err Ξ t1 b * err Ξ t2 b) := by
    intro Ξ a b
    have hSub : batchEst x g Ξ a b - batchExact x g a b =
        (1 / (T : ℝ)) * ∑ t : Fin T, x t a * err Ξ t b := by
      simp only [batchEst, batchExact, Matrix.of_apply, err, Pi.sub_apply]
      rw [← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      refine Finset.sum_congr rfl fun t _ ↦ ?_
      ring
    rw [hSub, sq]
    have hMul : ((1 / (T : ℝ)) * ∑ t : Fin T, x t a * err Ξ t b) *
        ((1 / (T : ℝ)) * ∑ t : Fin T, x t a * err Ξ t b) =
        (1 / (T : ℝ) ^ 2) *
          ((∑ t1 : Fin T, x t1 a * err Ξ t1 b) * (∑ t2 : Fin T, x t2 a * err Ξ t2 b)) := by ring
    rw [hMul, Finset.sum_mul]
    congr 1
    refine Finset.sum_congr rfl fun t1 _ ↦ ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun t2 _ ↦ ?_
    ring
  simp_rw [hDiff]
  unfold batchExp
  simp_rw [lexp_sum, lexp_mul, lexp_sum, lexp_mul]
  have hPair : ∀ (b : Fin d) (t1 t2 : Fin T),
      lExp T k d (fun Ξ ↦ err Ξ t1 b * err Ξ t2 b) =
        if t1 = t2 then kExp k d (fun ξ ↦ (probeK ξ (g t1) b - g t1 b) *
          (probeK ξ (g t1) b - g t1 b)) else 0 := by
    intro b t1 t2
    change batchExp T k d (fun Ξ ↦ err Ξ t1 b * err Ξ t2 b) = _
    by_cases h : t1 = t2
    · subst h
      simp only [↓reduceIte, err, Pi.sub_apply]
      exact bexp_marg t1 (fun ξ ↦ (probeK ξ (g t1) b - g t1 b) *
        (probeK ξ (g t1) b - g t1 b))
    · simp only [h, ↓reduceIte, err, Pi.sub_apply]
      rw [bexp_pair h (fun ξ ↦ probeK ξ (g t1) b - g t1 b)
        (fun ξ ↦ probeK ξ (g t2) b - g t2 b)]
      have hZero : kExp k d (fun ξ ↦ probeK ξ (g t1) b - g t1 b) = 0 := by
        rw [kexp_sub, kprobe_unbiased hk, kexp_const, sub_self]
      rw [hZero, zero_mul]
  have hSwap :
      ∑ a : Fin p, ∑ b : Fin d, (1 / (T : ℝ) ^ 2) *
        ∑ t1 : Fin T, ∑ t2 : Fin T,
          (x t1 a * x t2 a) * lExp T k d (fun Ξ ↦ err Ξ t1 b * err Ξ t2 b) =
      (1 / (T : ℝ) ^ 2) *
        ∑ t1 : Fin T, (x t1 ⬝ᵥ x t1) *
          kExp k d (fun ξ ↦ (probeK ξ (g t1) - g t1) ⬝ᵥ (probeK ξ (g t1) - g t1)) := by
    have hInner : ∀ (a : Fin p) (b : Fin d),
        ∑ t1 : Fin T, ∑ t2 : Fin T,
          (x t1 a * x t2 a) * lExp T k d (fun Ξ ↦ err Ξ t1 b * err Ξ t2 b) =
        ∑ t1 : Fin T, (x t1 a * x t1 a) *
          kExp k d (fun ξ ↦ (probeK ξ (g t1) b - g t1 b) * (probeK ξ (g t1) b - g t1 b)) := by
      intro a b
      refine Finset.sum_congr rfl fun t1 _ ↦ ?_
      rw [Finset.sum_eq_single t1]
      · exact congrArg ((x t1 a * x t1 a) * ·) (by simpa using hPair b t1 t1)
      · intro t2 _ ht2
        have hz : lExp T k d (fun Ξ ↦ err Ξ t1 b * err Ξ t2 b) = 0 := by
          simpa [Ne.symm ht2] using hPair b t1 t2
        rw [hz, mul_zero]
      · intro ht1
        exact (ht1 (Finset.mem_univ t1)).elim
    simp_rw [hInner, ← Finset.mul_sum]
    congr 1
    rw [Finset.sum_comm]
    simp_rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin p)))
      (t := (Finset.univ : Finset (Fin T)))]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t1 _ ↦ ?_
    simp only [dotProduct, Pi.sub_apply, kexp_sum, Finset.sum_mul, Finset.mul_sum]
  rw [hSwap]
  simp_rw [kprobe_var hk]
  have hPull :
      ∑ t : Fin T, (x t ⬝ᵥ x t) * ((((d : ℝ) - 1) / (k : ℝ)) * (g t ⬝ᵥ g t)) =
        (((d : ℝ) - 1) / (k : ℝ)) * ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun t _ ↦ ?_
    ring
  rw [hPull]
  ring

/-- Exact `p T` (`d_in T`) variance separation over weight-space Rademacher ZO on `p × d`
matrices: `((d - 1) / (k T)) * (p T) ≤ (p d - 1) / k` for all `p ≥ 1, d ≥ 1, k ≥ 1, T ≥ 1`. -/
theorem zo_gain {p d k T : ℕ} (hp : 1 ≤ p) (hd : 1 ≤ d) (hk : 0 < k) (hT : 0 < T) :
    (((d : ℝ) - 1) / ((k : ℝ) * (T : ℝ))) * ((p : ℝ) * (T : ℝ)) ≤
      (((p : ℝ) * (d : ℝ) - 1) / (k : ℝ)) := by
  have hkPos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hTPos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT
  have hp1 : (1 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp
  have hd1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hLhs :
      (((d : ℝ) - 1) / ((k : ℝ) * (T : ℝ))) * ((p : ℝ) * (T : ℝ)) =
        (((d : ℝ) - 1) * (p : ℝ)) / (k : ℝ) := by
    field_simp [hkPos.ne', hTPos.ne']
  rw [hLhs]
  apply div_le_div_of_nonneg_right _ hkPos.le
  nlinarith

/-- Exact phase-transition threshold for depth-1 batch-averaged activation perturbation:
if batch coherence `γ > 0` satisfies `γ * (1/T) ∑_t ‖x_t‖² ‖g_t‖² ≤ ‖G⋆‖_F²` and
`d - 1 ≤ η γ k T`, then the exact Frobenius variance is at most `η ‖G⋆‖_F²`. -/
theorem snr_thresh {T k p d : ℕ} (hT : 0 < T) (hk : 0 < k)
    (x : Fin T → Fin p → ℝ) (g : Fin T → Fin d → ℝ) {γ η : ℝ} (hγ : 0 < γ)
    (hCoh : γ * ((1 / (T : ℝ)) * ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t)) ≤
      ∑ a : Fin p, ∑ b : Fin d, (batchExact x g a b) ^ 2)
    (hThresh : (d : ℝ) - 1 ≤ η * γ * (k : ℝ) * (T : ℝ)) :
    batchExp T k d (fun Ξ ↦
      ∑ a : Fin p, ∑ b : Fin d, (batchEst x g Ξ a b - batchExact x g a b) ^ 2) ≤
      η * ∑ a : Fin p, ∑ b : Fin d, (batchExact x g a b) ^ 2 := by
  rw [batch_var hk]
  cases d with
  | zero =>
    simp [dotProduct]
  | succ d' =>
    have hTPos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT
    have hkPos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
    have hSumNN : 0 ≤ ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t) := by
      refine Finset.sum_nonneg fun t _ ↦ mul_nonneg ?_ ?_
      · exact Finset.sum_nonneg fun a _ ↦ mul_self_nonneg _
      · exact Finset.sum_nonneg fun b _ ↦ mul_self_nonneg _
    have hStep1 :
        ((((d' + 1 : ℕ) : ℝ) - 1) / ((k : ℝ) * (T : ℝ) ^ 2)) *
          ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t) ≤
        (η * γ / (T : ℝ)) * ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t) := by
      apply mul_le_mul_of_nonneg_right _ hSumNN
      have hDiv : (((d' + 1 : ℕ) : ℝ) - 1) / ((k : ℝ) * (T : ℝ) ^ 2) ≤
          (η * γ * (k : ℝ) * (T : ℝ)) / ((k : ℝ) * (T : ℝ) ^ 2) :=
        div_le_div_of_nonneg_right hThresh (by positivity)
      have hSimp : (η * γ * (k : ℝ) * (T : ℝ)) / ((k : ℝ) * (T : ℝ) ^ 2) = η * γ / (T : ℝ) := by
        field_simp [hkPos.ne', hTPos.ne']
      linarith
    have hStep2 :
        (η * γ / (T : ℝ)) * ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t) =
          η * (γ * ((1 / (T : ℝ)) * ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t))) := by ring
    have hd1 : (1 : ℝ) ≤ ((d' + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le d')
    have hpos : 0 < γ * (k : ℝ) * (T : ℝ) := by positivity
    have hη : 0 ≤ η := by nlinarith
    calc
      ((((d' + 1 : ℕ) : ℝ) - 1) / ((k : ℝ) * (T : ℝ) ^ 2)) *
          ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t)
          ≤ (η * γ / (T : ℝ)) * ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t) := hStep1
      _ = η * (γ * ((1 / (T : ℝ)) * ∑ t : Fin T, (x t ⬝ᵥ x t) * (g t ⬝ᵥ g t))) := hStep2
      _ ≤ η * ∑ a : Fin p, ∑ b : Fin (d' + 1), (batchExact x g a b) ^ 2 :=
            mul_le_mul_of_nonneg_left hCoh hη

end

end

end BauxResearch.Optimization.ForwardLimits
