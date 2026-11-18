module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import BauxResearch.Bench.Template

/-!
# Sealed Benchmark Setup: Coupled Nonconvex Tied-Embedding Alias-Pullback LMO (`TiedAlias`)

General **coupled, nonconvex** dual-role tied-embedding optimization setup grounded in Lagzian et
al. (`[LHZ+26]`, `arXiv:2610.01395`, Oct 2026, *AF-Muon: An AdamW-Free Muon Optimizer for
Tied-Embedding Models*) and `VISION.md` (`VQ-06`, where `embedding_readout` is `50.5%` of
`mhc4`'s `265.6M` parameters under Zipfian token frequency skew):

- A hard-tied vocabulary table `E : Fin V → EuclideanSpace ℝ (Fin d)` minimizes an arbitrary
  **coupled nonconvex** objective `F : (Fin V → ℝ^d) → ℝ` (allowing full cross-row softmax and
  lookup-path interaction, as well as sparse zero-gradient rows `∇_v F(E) = 0`) satisfying
  row-wise smoothness `F(E') ≤ F(E) + ∑ v, ⟨∇_v F(E), E'_v - E_v⟩ + ½ ∑ v, L_v ‖E'_v - E_v‖²`
  with total smoothness `L_tot = ∑ v, L_v`.
- Updates obey the **alias-pullback intersection norm** (`[LHZ+26]`, Eq. 3):
  `‖U‖_{tie,c} = max(max_v ‖U_v‖₂ / √d, max_{v,j} |U_{v,j}| / c)` (`c ≥ 1`), unifying lookup-row
  energy control (`‖U_v‖₂ ≤ √d`) and output-classifier entrywise cap (`|U_{v,j}| ≤ c`, bounding
  `PAPR ≤ c²`) using **zero second-moment state**.
- **Strict information-flow isolation:** `Public` exposes `(vocab, dim, cap, totalSmooth, initGap,
  tol, initPt)` (NO convexity, NO PL constant `μ`, NO decoupled row objectives, NO positivity
  restriction on row gradients — sparse zero-occurrence rows are fully admissible).
- **Single-point stationarity output:** the algorithm returns ONE single table `E_out` achieving
  coupled row-`ℓ₂` stationarity `∑ v, ‖∇_v F(E_out)‖₂ ≤ ε` (zero trajectory/unqueried-point
  loopholes).
-/

namespace BauxResearch.Bench.TiedAlias

@[expose] public section

noncomputable section

open BauxResearch.Bench
open scoped BigOperators

/-- Alias-pullback feasibility predicate `u ∈ C_c` for a single embedding row (`[LHZ+26]`, Eq. 3):
`‖u‖² ≤ d` (unit RMS) and `∀ j, |u j| ≤ cap` (entrywise cap). -/
def rowFeas {d : ℕ} (cap : ℝ) (u : EuclideanSpace ℝ (Fin d)) : Prop :=
  ‖u‖ ^ 2 ≤ (d : ℝ) ∧ ∀ j : Fin d, |u j| ≤ cap

/-- Alias-pullback clipped-row map `u_j = sign(b_j) min(c, τ |b_j|)` with multiplier `τ ≥ 0`. -/
def clipVec {d : ℕ} (cap tau : ℝ) (b : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 (fun j : Fin d ↦
    if 0 < b j then min cap (tau * b j)
    else if b j < 0 then -min cap (tau * (-b j))
    else 0)

/-- Coupled row-`ℓ₂` gradient stationarity measure `∑ v, ‖∇_v F(E)‖₂` across all `V` rows. -/
def gradSum {V d : ℕ} (g : Fin V → EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∑ v : Fin V, ‖g v‖

/-- Public problem data observed by the optimizer: vocabulary size `V`, width `d`, entrywise cap
`c ≥ 1`, total row-wise smoothness `L_tot = ∑ v, L_v`, initial suboptimality gap `Δ₀`, target
stationarity `ε`, and initial table `E₀`. The coupled nonconvex objective `F`, per-row smoothness
profile `L_v`, and optimal value `F⋆` are hidden inside `TiedInst`. -/
structure TiedPub where
  vocab : ℕ
  dim : ℕ
  cap : ℝ
  totalSmooth : ℝ
  initGap : ℝ
  tol : ℝ
  initPt : Fin vocab → EuclideanSpace ℝ (Fin dim)

/-- Arbitrary coupled nonconvex objective `F : (Fin V → ℝ^d) → ℝ` with hidden per-row smoothness
weights `L_v ≥ 0` summing to at most `totalSmooth` (allowing sparse `∇_v F(E) = 0` rows and
arbitrary cross-row softmax/lookup coupling). -/
structure TiedInst (p : TiedPub) where
  obj : (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim)) → ℝ
  grad : (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim)) →
    (Fin p.vocab → EuclideanSpace ℝ (Fin p.dim))
  rowSmooth : Fin p.vocab → ℝ
  optVal : ℝ
  hRowNonneg : ∀ v, 0 ≤ rowSmooth v
  hSmoothSum : ∑ v : Fin p.vocab, rowSmooth v ≤ p.totalSmooth
  hLower : ∀ E, optVal ≤ obj E
  hInit : obj p.initPt - optVal ≤ p.initGap
  hSmooth :
    ∀ E E',
      obj E' ≤
        obj E + (∑ v : Fin p.vocab, inner ℝ (grad E v) (E' v - E v)) +
          (1 / 2) * ∑ v : Fin p.vocab, rowSmooth v * ‖E' v - E v‖ ^ 2

/-- Baseline Sign-endpoint (`c = 1`, SCION-style Sign) query budget on coupled nonconvex
tied-embedding optimization: `⌈2 d L_tot Δ₀ / ε²⌉`. -/
def signBudget (p : TiedPub) : ℕ :=
  Nat.ceil (2 * (p.dim : ℝ) * p.totalSmooth * p.initGap / p.tol ^ 2)

/-- Interior clipped-row LMO (`c ∈ [1, √d]`, AF-Muon) query budget achieving a `min(c², d)×`
speedup over Sign (`9×` at `c = 3`) while preserving `PAPR ≤ c²` and zero second-moment state:
`⌈2 d L_tot Δ₀ / (min(c², d) ε²)⌉`. -/
def tiedBudget (p : TiedPub) : ℕ :=
  Nat.ceil (2 * (p.dim : ℝ) * p.totalSmooth * p.initGap /
    (min (p.cap ^ 2) (p.dim : ℝ) * p.tol ^ 2))

/-- Information-theoretic query floor: any nontrivial smoothness-gap target requires at least one
oracle query. -/
def tiedFloor (p : TiedPub) : ℕ :=
  if p.tol ^ 2 < 2 * p.totalSmooth * p.initGap then 1 else 0

/-- Sealed benchmark setup for general coupled nonconvex tied-embedding optimization returning a
single stationary table `E_out` with `∑ v, ‖∇_v F(E_out)‖₂ ≤ ε`. -/
def tiedSpec : Setup.{0, 0, 0} where
  Public := TiedPub
  Params := TiedPub
  pub := fun p ↦ p
  Seed _ := Unit
  Inst := TiedInst
  Query pub := Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim)
  Reply pub := Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim)
  Output pub := Fin pub.vocab → EuclideanSpace ℝ (Fin pub.dim)
  valid p :=
    0 < p.vocab ∧
      0 < p.dim ∧
      1 ≤ p.cap ∧
      0 < p.totalSmooth ∧
      0 < p.initGap ∧
      0 < p.tol
  admissible _ inst o :=
    ∀ t s E, o.answer t s E = inst.grad E
  succeeds p inst out :=
    gradSum (inst.grad (out ())) ≤ p.tol

end

end

end BauxResearch.Bench.TiedAlias
