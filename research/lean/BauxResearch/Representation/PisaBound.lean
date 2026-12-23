module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic

/-!
# Exact Separation of PISA, Quest, and Ball-Box Attention Bounds (`PisaBound`)

Formalizes an exact mathematical comparison of three block-level attention scoring envelopes over a
finite nonempty block of keys `K : ι → Fin d → ℝ` and query `q : Fin d → ℝ`:

1. **PISA (`arXiv:2609.31093`) — Child-Mean LogSumExp Lower Bound (`pisa_lower`, `pisa_miss`):**
   Proves Appendix A.1 Eq. 51–53 via Jensen's inequality on `Real.exp`:
   `dotV q (blkMean parent) ≤ pisaLse q C ≤ rawLse q parent`.
   Exhibits an antipodal needle witness (`K 0 = +α`, `K 1 = -α`, `q = 1`) where `pisaLse = 0` by
   exact mean cancellation while `rawLse ≥ α - log 2` and `max_i (q · K_i) = α`, showing the PISA
   lower-bound gap is unbounded as `α → ∞`.
2. **Quest (`arXiv:2406.10774`) — Axis-Aligned Min-Max Box Upper Bound (`quest_cr`, `quest_upper`,
   `quest_bloat`):**
   Proves the exact center-radius identity for `questBox`, admissibility `dotV q (K i) ≤ questBox`
   and `rawLse q K ≤ questBox` (zero needle cancellation), and the standard-basis witness in `ℝ^d`
   where `‖q‖₂ = 1`, `dotV q (K i) = rawLse q K = 1 / √d`, yet `questBox = √d = d * (1 / √d)`.
3. **Ball-Box Intersection & Certified Branch-and-Bound (`box_dom`, `box_tight`, `lse_sandwich`,
   `pisa_box`, `prune_safe`):**
   Proves `ballBox = min (ballBound, questBox)` is an admissible upper bound never looser than
   Quest, recovers the exact needle `α` on the antipodal witness, stays `≤ 1 / √d + √(1 - 1 / d) ≤
   2` on the standard-basis witness (strictly tighter than Quest for every `d ≥ 3`, and in
   particular every `d ≥ 5`), lifts child-level lower/upper envelopes to an exact parent-level
   LogSumExp sandwich, and certifies exact Top-`K` branch-and-bound pruning.
-/

namespace BauxResearch.Representation.PisaBound

@[expose] public section

noncomputable section

open scoped BigOperators

/-! ### 1. Block Statistics and Envelopes -/

section BlockStats

/-- Euclidean inner product `q · k = ∑_j q_j k_j` on `Fin d → ℝ`. -/
def dotV {d : ℕ} (q k : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, q j * k j

/-- Normalized raw-key LogSumExp `log ((∑_i exp(q · K_i)) / |ι|)`. -/
def rawLse {ι : Type*} [Fintype ι] {d : ℕ} (q : Fin d → ℝ) (K : ι → Fin d → ℝ) : ℝ :=
  Real.log ((∑ i : ι, Real.exp (dotV q (K i))) / (Fintype.card ι : ℝ))

/-- Coordinatewise block mean `(∑_i K_i) / |ι|`. -/
def blkMean {ι : Type*} [Fintype ι] {d : ℕ} (K : ι → Fin d → ℝ) (j : Fin d) : ℝ :=
  (∑ i : ι, K i j) / (Fintype.card ι : ℝ)

/-- Child-mean PISA score over `g` equally-sized children `C : Fin g → Fin m → Fin d → ℝ`. -/
def pisaLse {g m d : ℕ} (q : Fin d → ℝ) (C : Fin g → Fin m → Fin d → ℝ) : ℝ :=
  Real.log ((∑ r : Fin g, Real.exp (dotV q (blkMean (C r)))) / (g : ℝ))

/-- Quest axis-aligned coordinatewise min-max box upper bound `∑_j max(q_j lo_j, q_j hi_j)`. -/
def questBox {d : ℕ} (q lo hi : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, max (q j * lo j) (q j * hi j)

/-- Euclidean ball upper bound `q · μ + ‖q‖₂ R`. -/
def ballBound {d : ℕ} (q μ : Fin d → ℝ) (R : ℝ) : ℝ :=
  dotV q μ + Real.sqrt (∑ j : Fin d, q j ^ 2) * R

/-- Ball-Box intersection upper bound `min (ballBound q μ R) (questBox q lo hi)`. -/
def ballBox {d : ℕ} (q μ lo hi : Fin d → ℝ) (R : ℝ) : ℝ :=
  min (ballBound q μ R) (questBox q lo hi)

/-- Center-radius equivalence for the Quest axis-aligned bounding box. -/
theorem quest_cr {d : ℕ} (q lo hi : Fin d → ℝ) (h : ∀ j, lo j ≤ hi j) :
    questBox q lo hi =
      dotV q (fun j ↦ (hi j + lo j) / 2) + ∑ j : Fin d, |q j| * ((hi j - lo j) / 2) := by
  unfold questBox dotV
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ ↦ ?_
  rcases le_total 0 (q j) with hq | hq
  · rw [abs_of_nonneg hq, max_eq_right (mul_le_mul_of_nonneg_left (h j) hq)]
    ring
  · rw [abs_of_nonpos hq, max_eq_left (mul_le_mul_of_nonpos_left (h j) hq)]
    ring

/-- Linearity of `dotV` through `blkMean`. -/
lemma dot_mean {ι : Type*} [Fintype ι] {d : ℕ} (q : Fin d → ℝ) (K : ι → Fin d → ℝ) :
    dotV q (blkMean K) = (∑ i : ι, dotV q (K i)) / (Fintype.card ι : ℝ) := by
  unfold dotV blkMean
  calc
    ∑ j : Fin d, q j * ((∑ i : ι, K i j) / (Fintype.card ι : ℝ))
      = ∑ j : Fin d, (∑ i : ι, q j * K i j) / (Fintype.card ι : ℝ) := by
        refine Finset.sum_congr rfl fun j _ ↦ ?_
        rw [mul_div_assoc', Finset.mul_sum]
    _ = (∑ j : Fin d, ∑ i : ι, q j * K i j) / (Fintype.card ι : ℝ) := by
        rw [Finset.sum_div]
    _ = (∑ i : ι, ∑ j : Fin d, q j * K i j) / (Fintype.card ι : ℝ) := by
        rw [Finset.sum_comm]

/-- Finite uniform Jensen inequality for `Real.exp`. -/
lemma exp_jensen {ι : Type*} [Fintype ι] [Nonempty ι] (f : ι → ℝ) :
    Real.exp ((∑ i : ι, f i) / (Fintype.card ι : ℝ)) ≤
      (∑ i : ι, Real.exp (f i)) / (Fintype.card ι : ℝ) := by
  have hcard_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hcard_ne : (Fintype.card ι : ℝ) ≠ 0 := ne_of_gt hcard_pos
  have hw0 : ∀ i ∈ (Finset.univ : Finset ι), (0 : ℝ) ≤ (Fintype.card ι : ℝ)⁻¹ :=
    fun _ _ ↦ inv_nonneg.mpr (le_of_lt hcard_pos)
  have hw1 : ∑ _i ∈ (Finset.univ : Finset ι), (Fintype.card ι : ℝ)⁻¹ = 1 := by
    simp [hcard_ne]
  have hmem : ∀ i ∈ (Finset.univ : Finset ι), f i ∈ (Set.univ : Set ℝ) :=
    fun _ _ ↦ Set.mem_univ _
  have hJ := convexOn_exp.map_sum_le hw0 hw1 hmem
  simpa [smul_eq_mul, div_eq_inv_mul, Finset.mul_sum] using hJ

/-- Block-mean score is always a lower bound on normalized raw-key LogSumExp. -/
lemma mean_lse {ι : Type*} [Fintype ι] [Nonempty ι] {d : ℕ}
    (q : Fin d → ℝ) (K : ι → Fin d → ℝ) :
    dotV q (blkMean K) ≤ rawLse q K := by
  rw [dot_mean, rawLse]
  have hpos : 0 < Real.exp ((∑ i : ι, dotV q (K i)) / (Fintype.card ι : ℝ)) := Real.exp_pos _
  calc
    (∑ i : ι, dotV q (K i)) / (Fintype.card ι : ℝ)
      = Real.log (Real.exp ((∑ i : ι, dotV q (K i)) / (Fintype.card ι : ℝ))) :=
        (Real.log_exp _).symm
    _ ≤ Real.log ((∑ i : ι, Real.exp (dotV q (K i))) / (Fintype.card ι : ℝ)) :=
        Real.log_le_log hpos (exp_jensen (fun i ↦ dotV q (K i)))

/-- Any pointwise upper bound on key dot products bounds normalized raw-key LogSumExp. -/
lemma lse_le {ι : Type*} [Fintype ι] [Nonempty ι] {d : ℕ}
    (q : Fin d → ℝ) (K : ι → Fin d → ℝ) (U : ℝ) (hU : ∀ i, dotV q (K i) ≤ U) :
    rawLse q K ≤ U := by
  unfold rawLse
  have hcard_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hsum_pos : 0 < ∑ i : ι, Real.exp (dotV q (K i)) :=
    Finset.sum_pos (fun i _ ↦ Real.exp_pos _) Finset.univ_nonempty
  have hdiv_pos : 0 < (∑ i : ι, Real.exp (dotV q (K i))) / (Fintype.card ι : ℝ) :=
    div_pos hsum_pos hcard_pos
  have hsum_le : ∑ i : ι, Real.exp (dotV q (K i)) ≤ (Fintype.card ι : ℝ) * Real.exp U := by
    calc
      ∑ i : ι, Real.exp (dotV q (K i))
        ≤ ∑ _i : ι, Real.exp U :=
          Finset.sum_le_sum fun i _ ↦ Real.exp_le_exp.mpr (hU i)
      _ = (Fintype.card ι : ℝ) * Real.exp U := by simp
  calc
    Real.log ((∑ i : ι, Real.exp (dotV q (K i))) / (Fintype.card ι : ℝ))
      ≤ Real.log (Real.exp U) := by
        refine Real.log_le_log hdiv_pos ?_
        rw [div_le_iff₀ hcard_pos]
        simpa [mul_comm] using hsum_le
    _ = U := Real.log_exp U

end BlockStats

/-! ### 2. Exact Characterization of PISA (`arXiv:2609.31093`) -/

section PisaBounds

/-- Exact formalization of PISA (`arXiv:2609.31093`, Appendix A.1, Eqs. 51–53):
`q · μ_parent ≤ pisaLse q C ≤ rawLse q parent`. -/
theorem pisa_lower {g m d : ℕ} (hg : 0 < g) (hm : 0 < m)
    (q : Fin d → ℝ) (C : Fin g → Fin m → Fin d → ℝ) :
    dotV q (blkMean (fun p : Fin g × Fin m ↦ C p.1 p.2)) ≤ pisaLse q C ∧
      pisaLse q C ≤ rawLse q (fun p : Fin g × Fin m ↦ C p.1 p.2) := by
  have : Nonempty (Fin g) := ⟨⟨0, hg⟩⟩
  have : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  have hg_pos : (0 : ℝ) < (g : ℝ) := Nat.cast_pos.mpr hg
  have hmean_eq :
      blkMean (fun p : Fin g × Fin m ↦ C p.1 p.2) = blkMean (fun r : Fin g ↦ blkMean (C r)) := by
    funext j
    unfold blkMean
    simp only [Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Fintype.sum_prod_type]
    rw [← Finset.sum_div, div_div, mul_comm (m : ℝ) (g : ℝ)]
  constructor
  · rw [hmean_eq]
    simpa [pisaLse, rawLse] using mean_lse q (fun r : Fin g ↦ blkMean (C r))
  · unfold pisaLse rawLse
    simp only [Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Fintype.sum_prod_type]
    have hnum_pos : 0 < ∑ r : Fin g, Real.exp (dotV q (blkMean (C r))) :=
      Finset.sum_pos (fun _ _ ↦ Real.exp_pos _) Finset.univ_nonempty
    refine Real.log_le_log (div_pos hnum_pos hg_pos) ?_
    calc
      (∑ r : Fin g, Real.exp (dotV q (blkMean (C r)))) / (g : ℝ)
        ≤ (∑ r : Fin g, (∑ s : Fin m, Real.exp (dotV q (C r s))) / (m : ℝ)) / (g : ℝ) := by
          refine div_le_div_of_nonneg_right ?_ (le_of_lt hg_pos)
          refine Finset.sum_le_sum fun r _ ↦ ?_
          rw [dot_mean]
          simpa using exp_jensen (fun s : Fin m ↦ dotV q (C r s))
      _ = (∑ r : Fin g, ∑ s : Fin m, Real.exp (dotV q (C r s))) / ((g : ℝ) * (m : ℝ)) := by
          rw [← Finset.sum_div, div_div, mul_comm (m : ℝ) (g : ℝ)]

/-- Antipodal key pair `K 0 = +α`, `K 1 = -α` in `ℝ¹`. -/
def antiKey (α : ℝ) : Fin 2 → Fin 1 → ℝ :=
  fun i _ ↦ if i = 0 then α else -α

/-- Single-child grouping of the antipodal key pair (`g = 1`, `m = 2`, `d = 1`). -/
def antiChild (α : ℝ) : Fin 1 → Fin 2 → Fin 1 → ℝ :=
  fun _ ↦ antiKey α

/-- Unit scalar query `q = (1)` in `ℝ¹`. -/
def oneVec : Fin 1 → ℝ :=
  fun _ ↦ 1

/-- Antipodal needle separation witness for PISA: for every `α > 0`, exact mean cancellation forces
`pisaLse = 0` while `rawLse = log ((exp α + exp (-α)) / 2) ≥ α - log 2` and `max_i (q · K_i) = α`,
making the PISA lower-bound gap `rawLse - pisaLse` unbounded as `α → ∞`. -/
theorem pisa_miss (α : ℝ) (hα : 0 < α) :
    pisaLse oneVec (antiChild α) = 0 ∧
      rawLse oneVec (antiKey α) = Real.log ((Real.exp α + Real.exp (-α)) / 2) ∧
      α - Real.log 2 ≤ rawLse oneVec (antiKey α) ∧
      α - Real.log 2 ≤ rawLse oneVec (antiKey α) - pisaLse oneVec (antiChild α) ∧
      Finset.univ.sup' Finset.univ_nonempty (fun i : Fin 2 ↦ dotV oneVec (antiKey α i)) = α := by
  have hmean0 : blkMean (antiKey α) 0 = 0 := by
    simp [blkMean, antiKey, Fin.sum_univ_two]
  have hpisa : pisaLse oneVec (antiChild α) = 0 := by
    simp [pisaLse, antiChild, dotV, hmean0]
  have hdot0 : dotV oneVec (antiKey α 0) = α := by
    simp [dotV, oneVec, antiKey]
  have hdot1 : dotV oneVec (antiKey α 1) = -α := by
    simp [dotV, oneVec, antiKey]
  have hraw : rawLse oneVec (antiKey α) = Real.log ((Real.exp α + Real.exp (-α)) / 2) := by
    simp [rawLse, Fin.sum_univ_two, hdot0, hdot1]
  have hgap : α - Real.log 2 ≤ rawLse oneVec (antiKey α) := by
    rw [hraw]
    have h1 : Real.log (Real.exp α / 2) = α - Real.log 2 := by
      rw [Real.log_div (ne_of_gt (Real.exp_pos α)) (by norm_num), Real.log_exp]
    rw [← h1]
    refine Real.log_le_log (div_pos (Real.exp_pos α) (by norm_num)) ?_
    have hexp_pos : 0 < Real.exp (-α) := Real.exp_pos (-α)
    linarith
  have hsup :
      Finset.univ.sup' Finset.univ_nonempty (fun i : Fin 2 ↦ dotV oneVec (antiKey α i)) = α := by
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun i _ ↦ ?_
      fin_cases i
      · simp [hdot0]
      · simp [hdot1]; linarith
    · exact le_trans (le_of_eq hdot0.symm)
        (Finset.le_sup' (fun i : Fin 2 ↦ dotV oneVec (antiKey α i)) (Finset.mem_univ 0))
  refine ⟨hpisa, hraw, hgap, ?_, hsup⟩
  linarith

end PisaBounds

/-! ### 3. Exact Characterization of Quest (`arXiv:2406.10774`) -/

section QuestBounds

/-- Quest box admissibility: whenever `lo j ≤ K i j ≤ hi j` for all `i, j`, `questBox` upper-bounds
every individual key dot product (zero needle cancellation) and normalized raw-key LogSumExp. -/
theorem quest_upper {ι : Type*} [Fintype ι] [Nonempty ι] {d : ℕ}
    (q lo hi : Fin d → ℝ) (K : ι → Fin d → ℝ)
    (hK : ∀ i j, lo j ≤ K i j ∧ K i j ≤ hi j) :
    (∀ i : ι, dotV q (K i) ≤ questBox q lo hi) ∧ rawLse q K ≤ questBox q lo hi := by
  have hpt : ∀ i : ι, dotV q (K i) ≤ questBox q lo hi := by
    intro i
    unfold dotV questBox
    refine Finset.sum_le_sum fun j _ ↦ ?_
    rcases le_total 0 (q j) with hq | hq
    · exact le_trans (mul_le_mul_of_nonneg_left (hK i j).2 hq) (le_max_right _ _)
    · exact le_trans (mul_le_mul_of_nonpos_left (hK i j).1 hq) (le_max_left _ _)
  exact ⟨hpt, lse_le q K (questBox q lo hi) hpt⟩

/-- Standard basis keys `K i j = δ_{i,j}` in `ℝ^d`. -/
def stdKey (d : ℕ) : Fin d → Fin d → ℝ :=
  fun i j ↦ if i = j then 1 else 0

/-- Coordinatewise mean `μ j = 1 / d` of the standard basis in `ℝ^d`. -/
def stdMean (d : ℕ) : Fin d → ℝ :=
  fun _ ↦ 1 / (d : ℝ)

/-- Uniform unit-norm query `q j = 1 / √d` in `ℝ^d`. -/
def unifQ (d : ℕ) : Fin d → ℝ :=
  fun _ ↦ 1 / Real.sqrt (d : ℝ)

/-- Constant zero vector in `ℝ^d`. -/
def zeroVec (d : ℕ) : Fin d → ℝ :=
  fun _ ↦ 0

/-- Constant all-ones vector in `ℝ^d`. -/
def onesVec (d : ℕ) : Fin d → ℝ :=
  fun _ ↦ 1

/-- Exact unit Euclidean norm of `unifQ d` for every `d ≥ 1`. -/
lemma unif_norm {d : ℕ} (hd : 1 ≤ d) :
    Real.sqrt (∑ j : Fin d, unifQ d j ^ 2) = 1 := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr (by omega)
  have hsq : ∑ j : Fin d, unifQ d j ^ 2 = 1 := by
    simp only [unifQ, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      div_pow, one_pow, Real.sq_sqrt (le_of_lt hd_pos)]
    field_simp [ne_of_gt hd_pos]
  rw [hsq, Real.sqrt_one]

/-- High-dimensional Quest false-positive blowup witness: on the `d` standard basis keys in `ℝ^d`
with unit-norm query `q_j = 1 / √d`, every key has exact score `1 / √d` and `rawLse = 1 / √d`, yet
`questBox = √d = d * (1 / √d)` — an exact `d×` multiplicative overestimate. -/
theorem quest_bloat {d : ℕ} (hd : 1 ≤ d) :
    Real.sqrt (∑ j : Fin d, unifQ d j ^ 2) = 1 ∧
      (∀ i j : Fin d, zeroVec d j ≤ stdKey d i j ∧ stdKey d i j ≤ onesVec d j) ∧
      (∀ i : Fin d, dotV (unifQ d) (stdKey d i) = 1 / Real.sqrt (d : ℝ)) ∧
      rawLse (unifQ d) (stdKey d) = 1 / Real.sqrt (d : ℝ) ∧
      questBox (unifQ d) (zeroVec d) (onesVec d) = Real.sqrt (d : ℝ) ∧
      questBox (unifQ d) (zeroVec d) (onesVec d) = (d : ℝ) * (1 / Real.sqrt (d : ℝ)) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr (by omega)
  have hsqrt_pos : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd_pos
  have hbox : ∀ i j : Fin d, zeroVec d j ≤ stdKey d i j ∧ stdKey d i j ≤ onesVec d j := by
    intro i j
    unfold zeroVec onesVec stdKey
    split_ifs <;> norm_num
  have hdot : ∀ i : Fin d, dotV (unifQ d) (stdKey d i) = 1 / Real.sqrt (d : ℝ) := by
    intro i
    unfold dotV unifQ stdKey
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hj; simp [Ne.symm hj]
    · intro h; exact (h (Finset.mem_univ i)).elim
  have hraw : rawLse (unifQ d) (stdKey d) = 1 / Real.sqrt (d : ℝ) := by
    unfold rawLse
    simp only [hdot, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [mul_div_cancel_left₀ _ (ne_of_gt hd_pos), Real.log_exp]
  have hqmul :
      questBox (unifQ d) (zeroVec d) (onesVec d) = (d : ℝ) * (1 / Real.sqrt (d : ℝ)) := by
    unfold questBox unifQ zeroVec onesVec
    have hnn : (0 : ℝ) ≤ 1 / Real.sqrt (d : ℝ) := by positivity
    simp only [mul_zero, mul_one, max_eq_right hnn, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
  have hqsqrt : questBox (unifQ d) (zeroVec d) (onesVec d) = Real.sqrt (d : ℝ) := by
    rw [hqmul]
    field_simp [ne_of_gt hsqrt_pos]
    exact (Real.sq_sqrt (le_of_lt hd_pos)).symm
  exact ⟨unif_norm hd, hbox, hdot, hraw, hqsqrt, hqmul⟩

end QuestBounds

/-! ### 4. Ball-Box Intersection Dominance and Simultaneous Tightness -/

section BallBox

/-- Pointwise Euclidean ball admissibility via Cauchy-Schwarz. -/
lemma ball_upper {d : ℕ} (q k μ : Fin d → ℝ) (R : ℝ)
    (hR : Real.sqrt (∑ j : Fin d, (k j - μ j) ^ 2) ≤ R) :
    dotV q k ≤ ballBound q μ R := by
  unfold ballBound dotV
  have hdiff : ∑ j : Fin d, q j * k j - ∑ j : Fin d, q j * μ j =
      ∑ j : Fin d, q j * (k j - μ j) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    ring
  have hcs : ∑ j : Fin d, q j * (k j - μ j) ≤
      Real.sqrt (∑ j : Fin d, q j ^ 2) * Real.sqrt (∑ j : Fin d, (k j - μ j) ^ 2) :=
    Real.sum_mul_le_sqrt_mul_sqrt Finset.univ q (fun j ↦ k j - μ j)
  have hmul :
      Real.sqrt (∑ j : Fin d, q j ^ 2) * Real.sqrt (∑ j : Fin d, (k j - μ j) ^ 2) ≤
        Real.sqrt (∑ j : Fin d, q j ^ 2) * R :=
    mul_le_mul_of_nonneg_left hR (Real.sqrt_nonneg _)
  linarith

/-- Ball-Box admissibility and dominance over Quest: `ballBox` upper-bounds every individual key and
normalized raw-key LogSumExp while never exceeding `questBox`. -/
theorem box_dom {ι : Type*} [Fintype ι] [Nonempty ι] {d : ℕ}
    (q μ lo hi : Fin d → ℝ) (R : ℝ) (K : ι → Fin d → ℝ)
    (hK : ∀ i j, lo j ≤ K i j ∧ K i j ≤ hi j)
    (hR : ∀ i, Real.sqrt (∑ j : Fin d, (K i j - μ j) ^ 2) ≤ R) :
    (∀ i : ι, dotV q (K i) ≤ ballBox q μ lo hi R) ∧
      ballBox q μ lo hi R ≤ questBox q lo hi ∧
      rawLse q K ≤ ballBox q μ lo hi R := by
  have hq := (quest_upper q lo hi K hK).1
  have hpt : ∀ i : ι, dotV q (K i) ≤ ballBox q μ lo hi R := fun i ↦
    le_min (ball_upper q (K i) μ R (hR i)) (hq i)
  exact ⟨hpt, min_le_right _ _, lse_le q K (ballBox q μ lo hi R) hpt⟩

/-- Exact Euclidean radius `√(1 - 1 / d)` of every standard basis key around `stdMean d`. -/
lemma std_rad {d : ℕ} (hd : 1 ≤ d) (i : Fin d) :
    Real.sqrt (∑ j : Fin d, (stdKey d i j - stdMean d j) ^ 2) =
      Real.sqrt (1 - 1 / (d : ℝ)) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr (by omega)
  have hsum1 : ∑ j : Fin d, stdKey d i j = 1 := by
    unfold stdKey
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hj; simp [Ne.symm hj]
    · intro h; exact (h (Finset.mem_univ i)).elim
  have hsum2 : ∑ j : Fin d, stdKey d i j ^ 2 = 1 := by
    unfold stdKey
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hj; simp [Ne.symm hj]
    · intro h; exact (h (Finset.mem_univ i)).elim
  have hinner : ∑ j : Fin d, (stdKey d i j - stdMean d j) ^ 2 = 1 - 1 / (d : ℝ) := by
    have hexp : ∑ j : Fin d, (stdKey d i j - stdMean d j) ^ 2 =
        (∑ j : Fin d, stdKey d i j ^ 2) -
          2 * (1 / (d : ℝ)) * (∑ j : Fin d, stdKey d i j) +
          ∑ _j : Fin d, (1 / (d : ℝ)) ^ 2 := by
      calc
        ∑ j : Fin d, (stdKey d i j - stdMean d j) ^ 2
          = ∑ j : Fin d,
              (stdKey d i j ^ 2 - 2 * (1 / (d : ℝ)) * stdKey d i j + (1 / (d : ℝ)) ^ 2) := by
            refine Finset.sum_congr rfl fun j _ ↦ ?_
            unfold stdMean
            ring
        _ = (∑ j : Fin d, (stdKey d i j ^ 2 - 2 * (1 / (d : ℝ)) * stdKey d i j)) +
              ∑ _j : Fin d, (1 / (d : ℝ)) ^ 2 := Finset.sum_add_distrib
        _ = (∑ j : Fin d, stdKey d i j ^ 2) -
              (∑ j : Fin d, 2 * (1 / (d : ℝ)) * stdKey d i j) +
              ∑ _j : Fin d, (1 / (d : ℝ)) ^ 2 := by rw [Finset.sum_sub_distrib]
        _ = (∑ j : Fin d, stdKey d i j ^ 2) -
              2 * (1 / (d : ℝ)) * (∑ j : Fin d, stdKey d i j) +
              ∑ _j : Fin d, (1 / (d : ℝ)) ^ 2 := by rw [Finset.mul_sum]
    rw [hexp, hsum1, hsum2]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hd_pos]
    ring
  rw [hinner]

/-- Simultaneous tightness of Ball-Box on BOTH failure witnesses:
1. On PISA's antipodal witness (`±α`, `μ = 0`, `R = α`): `ballBox = α` (exact needle recovery).
2. On Quest's standard-basis witness (`e_1..e_d`, `μ_j = 1 / d`, `R = √(1 - 1 / d)`):
   `ballBox ≤ 1 / √d + √(1 - 1 / d) ≤ 2` for all `d ≥ 1`, and strictly `< questBox` for every
   `d ≥ 3` (and in particular every `d ≥ 5`). -/
theorem box_tight (α : ℝ) (hα : 0 < α) {d : ℕ} (hd : 1 ≤ d) :
    (blkMean (antiKey α) = zeroVec 1 ∧
      (∀ i : Fin 2, Real.sqrt (∑ j : Fin 1, (antiKey α i j - zeroVec 1 j) ^ 2) ≤ α) ∧
      ballBox oneVec (zeroVec 1) (fun _ ↦ -α) (fun _ ↦ α) α = α) ∧
    (blkMean (stdKey d) = stdMean d ∧
      (∀ i : Fin d,
        Real.sqrt (∑ j : Fin d, (stdKey d i j - stdMean d j) ^ 2) ≤
          Real.sqrt (1 - 1 / (d : ℝ))) ∧
      ballBox (unifQ d) (stdMean d) (zeroVec d) (onesVec d) (Real.sqrt (1 - 1 / (d : ℝ))) ≤
        1 / Real.sqrt (d : ℝ) + Real.sqrt (1 - 1 / (d : ℝ)) ∧
      1 / Real.sqrt (d : ℝ) + Real.sqrt (1 - 1 / (d : ℝ)) ≤ 2 ∧
      (3 ≤ d →
        ballBox (unifQ d) (stdMean d) (zeroVec d) (onesVec d) (Real.sqrt (1 - 1 / (d : ℝ))) <
          questBox (unifQ d) (zeroVec d) (onesVec d))) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr (by omega)
  have hsqrt_pos : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr hd_pos
  have hanti_mean : blkMean (antiKey α) = zeroVec 1 := by
    funext j
    fin_cases j
    simp [blkMean, antiKey, zeroVec, Fin.sum_univ_two]
  have hanti_rad :
      ∀ i : Fin 2, Real.sqrt (∑ j : Fin 1, (antiKey α i j - zeroVec 1 j) ^ 2) ≤ α := by
    intro i
    fin_cases i
    · simp [antiKey, zeroVec, Real.sqrt_sq (le_of_lt hα)]
    · simp [antiKey, zeroVec, Real.sqrt_sq (le_of_lt hα)]
  have hanti_bb : ballBox oneVec (zeroVec 1) (fun _ ↦ -α) (fun _ ↦ α) α = α := by
    unfold ballBox ballBound questBox dotV oneVec zeroVec
    have hmax : max (-α) α = α := max_eq_right (by linarith)
    simp [hmax]
  have hstd_mean : blkMean (stdKey d) = stdMean d := by
    funext j
    unfold blkMean stdKey stdMean
    have hcol : ∑ i : Fin d, (if i = j then (1 : ℝ) else 0) = 1 := by
      rw [Finset.sum_eq_single j]
      · simp
      · intro i _ hi; simp [hi]
      · intro h; exact (h (Finset.mem_univ j)).elim
    rw [hcol, Fintype.card_fin]
  have hstd_rad :
      ∀ i : Fin d,
        Real.sqrt (∑ j : Fin d, (stdKey d i j - stdMean d j) ^ 2) ≤
          Real.sqrt (1 - 1 / (d : ℝ)) := fun i ↦ le_of_eq (std_rad hd i)
  have hdot_mu : dotV (unifQ d) (stdMean d) = 1 / Real.sqrt (d : ℝ) := by
    unfold dotV unifQ stdMean
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hd_pos, ne_of_gt hsqrt_pos]
  have hball_eq :
      ballBound (unifQ d) (stdMean d) (Real.sqrt (1 - 1 / (d : ℝ))) =
        1 / Real.sqrt (d : ℝ) + Real.sqrt (1 - 1 / (d : ℝ)) := by
    unfold ballBound
    rw [hdot_mu, unif_norm hd, one_mul]
  have hbb_le :
      ballBox (unifQ d) (stdMean d) (zeroVec d) (onesVec d) (Real.sqrt (1 - 1 / (d : ℝ))) ≤
        1 / Real.sqrt (d : ℝ) + Real.sqrt (1 - 1 / (d : ℝ)) := by
    rw [← hball_eq]
    exact min_le_left _ _
  have hle2 : 1 / Real.sqrt (d : ℝ) + Real.sqrt (1 - 1 / (d : ℝ)) ≤ 2 := by
    have hd_ge1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
    have hsqrt_ge1 : 1 ≤ Real.sqrt (d : ℝ) := by
      rw [← Real.sqrt_one]
      exact Real.sqrt_le_sqrt hd_ge1
    have hterm1 : 1 / Real.sqrt (d : ℝ) ≤ 1 := div_le_one_of_le₀ hsqrt_ge1 (le_of_lt hsqrt_pos)
    have hterm2 : Real.sqrt (1 - 1 / (d : ℝ)) ≤ 1 := by
      rw [← Real.sqrt_one]
      refine Real.sqrt_le_sqrt ?_
      have : (0 : ℝ) ≤ 1 / (d : ℝ) := by positivity
      linarith
    linarith
  have hlt :
      3 ≤ d →
        ballBox (unifQ d) (stdMean d) (zeroVec d) (onesVec d) (Real.sqrt (1 - 1 / (d : ℝ))) <
          questBox (unifQ d) (zeroVec d) (onesVec d) := by
    intro hd3
    have hd_ge3 : (3 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd3
    have hqbox : questBox (unifQ d) (zeroVec d) (onesVec d) = Real.sqrt (d : ℝ) :=
      (quest_bloat hd).2.2.2.2.1
    rw [hqbox]
    refine lt_of_le_of_lt hbb_le ?_
    have hrhs_pos : 0 < Real.sqrt (d : ℝ) - 1 / Real.sqrt (d : ℝ) := by
      have : Real.sqrt (d : ℝ) - 1 / Real.sqrt (d : ℝ) = ((d : ℝ) - 1) / Real.sqrt (d : ℝ) := by
        field_simp [ne_of_gt hsqrt_pos]
        rw [Real.sq_sqrt (le_of_lt hd_pos)]
      rw [this]
      exact div_pos (by linarith) hsqrt_pos
    have hrad_lt : Real.sqrt (1 - 1 / (d : ℝ)) < Real.sqrt (d : ℝ) - 1 / Real.sqrt (d : ℝ) := by
      rw [Real.sqrt_lt' hrhs_pos]
      have hsq : (Real.sqrt (d : ℝ) - 1 / Real.sqrt (d : ℝ)) ^ 2 =
          ((d : ℝ) - 1) ^ 2 / (d : ℝ) := by
        have hsub : Real.sqrt (d : ℝ) - 1 / Real.sqrt (d : ℝ) =
            ((d : ℝ) - 1) / Real.sqrt (d : ℝ) := by
          field_simp [ne_of_gt hsqrt_pos]
          rw [Real.sq_sqrt (le_of_lt hd_pos)]
        rw [hsub, div_pow, Real.sq_sqrt (le_of_lt hd_pos)]
      rw [hsq]
      have hdiff_pos : 0 < ((d : ℝ) - 1) ^ 2 / (d : ℝ) - (1 - 1 / (d : ℝ)) := by
        have hfac : ((d : ℝ) - 1) ^ 2 / (d : ℝ) - (1 - 1 / (d : ℝ)) =
            ((d : ℝ) - 1) * ((d : ℝ) - 2) / (d : ℝ) := by
          field_simp [ne_of_gt hd_pos]
          ring
        rw [hfac]
        exact div_pos (mul_pos (by linarith) (by linarith)) hd_pos
      linarith
    linarith
  exact ⟨⟨hanti_mean, hanti_rad, hanti_bb⟩, ⟨hstd_mean, hstd_rad, hbb_le, hle2, hlt⟩⟩

end BallBox

/-! ### 5. Certified Parent-Level Sandwich and Top-K Branch-and-Bound Pruning -/

section Sandwich

/-- Exact hierarchical LogSumExp aggregation identity from `g` children of size `m` to parent. -/
lemma lse_hier {g m d : ℕ} (hm : 0 < m)
    (q : Fin d → ℝ) (C : Fin g → Fin m → Fin d → ℝ) :
    rawLse q (fun p : Fin g × Fin m ↦ C p.1 p.2) =
      Real.log ((∑ r : Fin g, Real.exp (rawLse q (C r))) / (g : ℝ)) := by
  have : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hexp_child : ∀ r : Fin g,
      Real.exp (rawLse q (C r)) = (∑ s : Fin m, Real.exp (dotV q (C r s))) / (m : ℝ) := by
    intro r
    unfold rawLse
    rw [Fintype.card_fin]
    exact Real.exp_log (div_pos
      (Finset.sum_pos (fun _ _ ↦ Real.exp_pos _) Finset.univ_nonempty) hm_pos)
  have hsum :
      (∑ p : Fin g × Fin m, Real.exp (dotV q (C p.1 p.2))) /
        (Fintype.card (Fin g × Fin m) : ℝ) =
      (∑ r : Fin g, Real.exp (rawLse q (C r))) / (g : ℝ) := by
    simp only [Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Fintype.sum_prod_type]
    calc
      (∑ r : Fin g, ∑ s : Fin m, Real.exp (dotV q (C r s))) / ((g : ℝ) * (m : ℝ))
        = (∑ r : Fin g, (∑ s : Fin m, Real.exp (dotV q (C r s))) / (m : ℝ)) / (g : ℝ) := by
          rw [← Finset.sum_div, div_div, mul_comm (m : ℝ) (g : ℝ)]
      _ = (∑ r : Fin g, Real.exp (rawLse q (C r))) / (g : ℝ) := by
          congr 1
          exact Finset.sum_congr rfl fun r _ ↦ (hexp_child r).symm
  exact congrArg Real.log hsum

/-- Parent-level LogSumExp sandwich: child-level certified bounds `lo r ≤ rawLse q (C r) ≤ hi r`
aggregate monotonically into exact parent-level LogSumExp lower and upper bounds. -/
theorem lse_sandwich {g m d : ℕ} (hg : 0 < g) (hm : 0 < m)
    (q : Fin d → ℝ) (C : Fin g → Fin m → Fin d → ℝ) (lo hi : Fin g → ℝ)
    (hlo : ∀ r : Fin g, lo r ≤ rawLse q (C r))
    (hhi : ∀ r : Fin g, rawLse q (C r) ≤ hi r) :
    Real.log ((∑ r : Fin g, Real.exp (lo r)) / (g : ℝ)) ≤
      rawLse q (fun p : Fin g × Fin m ↦ C p.1 p.2) ∧
      rawLse q (fun p : Fin g × Fin m ↦ C p.1 p.2) ≤
        Real.log ((∑ r : Fin g, Real.exp (hi r)) / (g : ℝ)) := by
  have : Nonempty (Fin g) := ⟨⟨0, hg⟩⟩
  have hg_pos : (0 : ℝ) < (g : ℝ) := Nat.cast_pos.mpr hg
  rw [lse_hier hm q C]
  constructor
  · refine Real.log_le_log
      (div_pos (Finset.sum_pos (fun _ _ ↦ Real.exp_pos _) Finset.univ_nonempty) hg_pos) ?_
    exact div_le_div_of_nonneg_right
      (Finset.sum_le_sum fun r _ ↦ Real.exp_le_exp.mpr (hlo r)) (le_of_lt hg_pos)
  · refine Real.log_le_log
      (div_pos (Finset.sum_pos (fun _ _ ↦ Real.exp_pos _) Finset.univ_nonempty) hg_pos) ?_
    exact div_le_div_of_nonneg_right
      (Finset.sum_le_sum fun r _ ↦ Real.exp_le_exp.mpr (hhi r)) (le_of_lt hg_pos)

/-- Certified PISA-Box parent sandwich: combines PISA child-mean lower bounds with Ball-Box
child-level upper bounds via `lse_sandwich`. -/
theorem pisa_box {g m d : ℕ} (hg : 0 < g) (hm : 0 < m)
    (q : Fin d → ℝ) (C : Fin g → Fin m → Fin d → ℝ)
    (μ loB hiB : Fin g → Fin d → ℝ) (R : Fin g → ℝ)
    (hbox : ∀ r s j, loB r j ≤ C r s j ∧ C r s j ≤ hiB r j)
    (hrad : ∀ r s, Real.sqrt (∑ j : Fin d, (C r s j - μ r j) ^ 2) ≤ R r) :
    pisaLse q C ≤ rawLse q (fun p : Fin g × Fin m ↦ C p.1 p.2) ∧
      rawLse q (fun p : Fin g × Fin m ↦ C p.1 p.2) ≤
        Real.log ((∑ r : Fin g,
          Real.exp (ballBox q (μ r) (loB r) (hiB r) (R r))) / (g : ℝ)) := by
  have : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  exact lse_sandwich hg hm q C
    (fun r ↦ dotV q (blkMean (C r)))
    (fun r ↦ ballBox q (μ r) (loB r) (hiB r) (R r))
    (fun r ↦ mean_lse q (C r))
    (fun r ↦ (box_dom q (μ r) (loB r) (hiB r) (R r) (C r) (hbox r) (hrad r)).2.2)

/-- Certified Top-`K` Branch-and-Bound Pruning Theorem: if `b ∉ S`, `S.card ≥ K`, and `U b < L s`
for every `s ∈ S`, then `b` is strictly beaten by all `s ∈ S` under the true score `F` and cannot
belong to any true Top-`K` set `T`. -/
theorem prune_safe {ι : Type*} (F L U : ι → ℝ)
    (hL : ∀ i, L i ≤ F i) (hU : ∀ i, F i ≤ U i)
    (b : ι) (S : Finset ι) (K : ℕ)
    (hK : K ≤ S.card) (hb : b ∉ S) (hprune : ∀ s ∈ S, U b < L s) :
    (∀ s ∈ S, F b < F s) ∧
      ∀ T : Finset ι, T.card ≤ K → (∀ i ∈ T, ∀ j, j ∉ T → F j ≤ F i) → b ∉ T := by
  have hbeat : ∀ s ∈ S, F b < F s := fun s hs ↦
    lt_of_le_of_lt (hU b) (lt_of_lt_of_le (hprune s hs) (hL s))
  refine ⟨hbeat, ?_⟩
  intro T hTcard hTop hbT
  have hsub : S ⊆ T := by
    intro s hs
    by_contra hsT
    exact not_lt_of_ge (hTop b hbT s hsT) (hbeat s hs)
  have hssub : S ⊂ T := Finset.ssubset_iff_subset_ne.mpr ⟨hsub, fun hEq ↦ hb (hEq ▸ hbT)⟩
  have hlt : S.card < T.card := Finset.card_lt_card hssub
  omega

end Sandwich

end

end

end BauxResearch.Representation.PisaBound
