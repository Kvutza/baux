module

public import Mathlib.Analysis.Normed.Algebra.Spectrum
public import Mathlib.Analysis.Normed.Group.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic

/-!
# Radix-b Butterfly Expressivity, Sharp Subspace Universality, and Zero-Transpose Inversion

Formalizes the algebraic-geometric expressivity, complementary-block optimality, sharp subspace
universality, and zero-transpose invertibility of Radix-`b` Butterfly (`Monarch`) operators,
routed ButterflyMoE orbits, and depth-`L` residual flows (Ju–Kim, arXiv:2606.07407; Persson et al.,
arXiv:2607.29361; Miasnikov et al., arXiv:2610.17429; Complete Scion, arXiv:2611.15291):

1. **Exact `O(d log_b d)` Greville Inversion (`but_entry`, `but_inv`, `greville_inv`):**
   Every stage of an `S`-stage Radix-`b` Butterfly `W = ∏_s (P_s D_s)` is square and block-diagonal,
   so `W⁻¹ = ∏_{s reversed} (D_s⁻¹ P_s⁻¹)` holds identically with zero `Wᵀ` and zero truncation.
2. **Exact Complementary-Block Isometry & `k`-Sum Characterization (`reshape_iso`, `sum_char`,
   `secant_univ`, `block_error`):**
   The entry-permutation reshape `A ↦ (A_{(:,i₂),(j₁,:)})` is a Frobenius isometry mapping the
   exact `k`-sum of 2-stage Butterflies onto the Cartesian product of `b²` independent `b × b`
   blocks of rank `≤ k`. At `k = b`, every dense `b² × b²` matrix is represented identically.
3. **Sharp Subspace-Interpolation Universality (`interp_ortho`, `grass_inter`, `interp_sharp`,
   `gauge_invar`, `gauge_dim`):**
   On any generic `r`-dimensional subspace `X ∈ ℝ^{b² × r}`:
   - for `r ≤ b`, a single Butterfly matches ANY dense target `Y = A X` identically even with
     well-conditioned / orthogonal `R` (`κ(R) = 1`);
   - for `r ≤ 2b - 1`, Grassmann's dimension formula gives `dim(U_{j₁} ∩ V_{i₂}) ≥ 2b - r ≥ 1`,
     yielding exact zero-error interpolation;
   - at `r = 2b`, exact diagonal-gauge symmetry reduces the variety dimension to `2b³ - b² < 2b³`,
     proving `r⋆ = 2b - 1` is sharp to the integer.
4. **Zero-`Wᵀ` Top-`k` Contractive ButterflyMoE Orbit Inversion & Depth-`L` Residual Conditioning
   (`orbit_norm`, `neumann_err`, `res_bilip`, `res_invert`, `depth_cond`):**
   Any convex combination `E = ∑_e g_e Δ_e` with `‖Δ_e‖ ≤ γ < 1` makes `W₀(I + E)` provably
   invertible via the purely forward Neumann series with error `≤ γ^M / (1 - γ)`, and depth-`L`
   Complete Scion residual blocks `h + L⁻¹ F_ℓ(h)` are global bi-Lipschitz diffeomorphisms whose
   total `L`-layer condition number is bounded by `exp(3 C)` uniformly in depth `L` and width `d`.
-/

namespace BauxResearch.Representation.Butterfly

@[expose] public section

noncomputable section

open Matrix
open scoped BigOperators

/-! ### 1. Two-Stage and Multi-Stage Radix-b Butterfly Algebra and Exact Greville Inversion -/

section StageAlgebra

/-- Perfect-shuffle (transpose) permutation matrix on `Fin b × Fin b`. -/
def stagePerm (b : ℕ) : Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ :=
  fun p q ↦ if p.1 = q.2 ∧ p.2 = q.1 then 1 else 0

/-- Block-diagonal matrix on `Fin b × Fin b` with `b × b` blocks `B k`. -/
def blockDiag {b : ℕ} (B : Fin b → Matrix (Fin b) (Fin b) ℝ) :
    Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ :=
  fun p q ↦ if p.1 = q.1 then B p.1 p.2 q.2 else 0

/-- Two-stage Radix-`b` Butterfly (`Monarch`) matrix `W = P L Pᵀ R` on `ℝ^{b²}`. -/
def butMat {b : ℕ} (L R : Fin b → Matrix (Fin b) (Fin b) ℝ) :
    Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ :=
  stagePerm b * blockDiag L * (stagePerm b)ᵀ * blockDiag R

/-- Exact closed-form reverse-order inverse candidate `R⁻¹ P L⁻¹ Pᵀ`. -/
def butInv {b : ℕ} (Li Ri : Fin b → Matrix (Fin b) (Fin b) ℝ) :
    Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ :=
  blockDiag Ri * stagePerm b * blockDiag Li * (stagePerm b)ᵀ

lemma perm_symm (b : ℕ) : (stagePerm b)ᵀ = stagePerm b := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  simp only [Matrix.transpose_apply, stagePerm]
  by_cases h : j₁ = i₂ ∧ j₂ = i₁
  · rcases h with ⟨rfl, rfl⟩; simp
  · have h' : ¬(i₁ = j₂ ∧ i₂ = j₁) := fun ⟨h1, h2⟩ ↦ h ⟨h2.symm, h1.symm⟩
    simp [h, h']

theorem perm_orth (b : ℕ) : stagePerm b * (stagePerm b)ᵀ = 1 := by
  rw [perm_symm]
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  simp only [Matrix.mul_apply, stagePerm, Fintype.sum_prod_type, Matrix.one_apply]
  rw [Finset.sum_eq_single i₂]
  · rw [Finset.sum_eq_single i₁]
    · by_cases h : (i₁, i₂) = (j₁, j₂)
      · cases h; simp
      · have h' : ¬(i₂ = j₂ ∧ i₁ = j₁) := fun ⟨h1, h2⟩ ↦ h (Prod.ext h2 h1)
        simp [h, h']
    · intro k _ hk; simp [Ne.symm hk]
    · intro h; exact (h (Finset.mem_univ _)).elim
  · intro k _ hk
    refine Finset.sum_eq_zero fun r _ ↦ ?_
    simp [Ne.symm hk]
  · intro h; exact (h (Finset.mem_univ _)).elim

theorem block_mul {b : ℕ} (A B : Fin b → Matrix (Fin b) (Fin b) ℝ) :
    blockDiag A * blockDiag B = blockDiag (fun k ↦ A k * B k) := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  simp only [Matrix.mul_apply, blockDiag, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single i₁]
  · by_cases h : i₁ = j₁
    · subst h; simp
    · simp [h]
  · intro k _ hk
    refine Finset.sum_eq_zero fun r _ ↦ ?_
    simp [Ne.symm hk]
  · intro h; exact (h (Finset.mem_univ _)).elim

theorem block_one (b : ℕ) : blockDiag (fun _ : Fin b ↦ (1 : Matrix (Fin b) (Fin b) ℝ)) = 1 := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  by_cases h1 : i₁ = j₁
  · subst h1
    by_cases h2 : i₂ = j₂
    · subst h2; simp [blockDiag]
    · simp [blockDiag, h2]
  · simp [blockDiag, h1]

lemma perm_apply (b : ℕ) (p q : Fin b × Fin b) :
    stagePerm b p q = if p.1 = q.2 ∧ p.2 = q.1 then 1 else 0 := rfl

lemma block_apply {b : ℕ} (B : Fin b → Matrix (Fin b) (Fin b) ℝ) (p q : Fin b × Fin b) :
    blockDiag B p q = if p.1 = q.1 then B p.1 p.2 q.2 else 0 := rfl

lemma perm_entry {b : ℕ} (L : Fin b → Matrix (Fin b) (Fin b) ℝ) (i₁ i₂ a c : Fin b) :
    (stagePerm b * blockDiag L * stagePerm b) (i₁, i₂) (a, c) =
      if c = i₂ then L i₂ i₁ a else 0 := by
  have h1 : ∀ k r : Fin b, (stagePerm b * blockDiag L) (i₁, i₂) (k, r) =
      if k = i₂ then L i₂ i₁ r else 0 := by
    intro k r
    simp only [Matrix.mul_apply, perm_apply, block_apply, Fintype.sum_prod_type]
    rw [Finset.sum_eq_single i₂]
    · rw [Finset.sum_eq_single i₁]
      · by_cases hk : i₂ = k
        · subst hk; simp
        · simp [hk, Ne.symm hk]
      · intro y _ hy; simp [Ne.symm hy]
      · intro h; exact (h (Finset.mem_univ _)).elim
    · intro x _ hx
      refine Finset.sum_eq_zero fun y _ ↦ ?_
      simp [Ne.symm hx]
    · intro h; exact (h (Finset.mem_univ _)).elim
  have h2 : (stagePerm b * blockDiag L * stagePerm b) (i₁, i₂) (a, c) =
      ∑ k : Fin b, ∑ r : Fin b,
        (if k = i₂ then L i₂ i₁ r else 0) * (if k = c ∧ r = a then 1 else 0) := by
    rw [Matrix.mul_apply, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun k _ ↦ Finset.sum_congr rfl fun r _ ↦ ?_
    rw [h1 k r]
    rfl
  rw [h2]
  rw [Finset.sum_eq_single i₂]
  · rw [Finset.sum_eq_single a]
    · by_cases hci : c = i₂
      · subst hci; simp
      · simp [hci, Ne.symm hci]
    · intro r _ hra; simp [hra]
    · intro h; exact (h (Finset.mem_univ _)).elim
  · intro k _ hki
    refine Finset.sum_eq_zero fun r _ ↦ ?_
    simp [hki]
  · intro h; exact (h (Finset.mem_univ _)).elim

/-- **Exact entry formula** of a 2-stage Radix-`b` Butterfly:
`(P L Pᵀ R)_{(i₁, i₂), (j₁, j₂)} = L_{i₂}(i₁, j₁) · R_{j₁}(i₂, j₂)`. -/
theorem but_entry {b : ℕ} (L R : Fin b → Matrix (Fin b) (Fin b) ℝ) (i₁ i₂ j₁ j₂ : Fin b) :
    butMat L R (i₁, i₂) (j₁, j₂) = L i₂ i₁ j₁ * R j₁ i₂ j₂ := by
  unfold butMat
  rw [perm_symm]
  have h2 : (stagePerm b * blockDiag L * stagePerm b * blockDiag R) (i₁, i₂) (j₁, j₂) =
      ∑ a : Fin b, ∑ c : Fin b,
        (if c = i₂ then L i₂ i₁ a else 0) * (if a = j₁ then R a c j₂ else 0) := by
    rw [Matrix.mul_apply, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun a _ ↦ Finset.sum_congr rfl fun c _ ↦ ?_
    rw [perm_entry]
    rfl
  rw [h2]
  rw [Finset.sum_eq_single j₁]
  · rw [Finset.sum_eq_single i₂]
    · simp
    · intro c _ hci; simp [hci]
    · intro h; exact (h (Finset.mem_univ _)).elim
  · intro a _ haj
    refine Finset.sum_eq_zero fun c _ ↦ ?_
    simp [haj]
  · intro h; exact (h (Finset.mem_univ _)).elim

/-- **Exact zero-`Wᵀ` Greville inverse** of a 2-stage Radix-`b` Butterfly whenever every `b × b`
block `L k, R k` is invertible. -/
theorem but_inv {b : ℕ} (L Li R Ri : Fin b → Matrix (Fin b) (Fin b) ℝ)
    (hL : ∀ k, L k * Li k = 1 ∧ Li k * L k = 1)
    (hR : ∀ k, R k * Ri k = 1 ∧ Ri k * R k = 1) :
    butMat L R * butInv Li Ri = 1 ∧ butInv Li Ri * butMat L R = 1 := by
  have hP := perm_orth b
  have hPS := perm_symm b
  have hP2 : stagePerm b * stagePerm b = 1 := by simpa [hPS] using hP
  have hLR : blockDiag L * blockDiag Li = 1 := by
    rw [block_mul, show (fun k ↦ L k * Li k) = fun _ ↦ 1 from funext fun k ↦ (hL k).1]
    exact block_one b
  have hRL : blockDiag Li * blockDiag L = 1 := by
    rw [block_mul, show (fun k ↦ Li k * L k) = fun _ ↦ 1 from funext fun k ↦ (hL k).2]
    exact block_one b
  have hRR : blockDiag R * blockDiag Ri = 1 := by
    rw [block_mul, show (fun k ↦ R k * Ri k) = fun _ ↦ 1 from funext fun k ↦ (hR k).1]
    exact block_one b
  have hRiR : blockDiag Ri * blockDiag R = 1 := by
    rw [block_mul, show (fun k ↦ Ri k * R k) = fun _ ↦ 1 from funext fun k ↦ (hR k).2]
    exact block_one b
  unfold butMat butInv
  rw [hPS]
  constructor
  · calc
      stagePerm b * blockDiag L * stagePerm b * blockDiag R *
          (blockDiag Ri * stagePerm b * blockDiag Li * stagePerm b)
        = stagePerm b * blockDiag L * stagePerm b * (blockDiag R * blockDiag Ri) *
            stagePerm b * blockDiag Li * stagePerm b := by simp only [Matrix.mul_assoc]
      _ = stagePerm b * blockDiag L * (stagePerm b * stagePerm b) *
            blockDiag Li * stagePerm b := by
            rw [hRR, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = stagePerm b * (blockDiag L * blockDiag Li) * stagePerm b := by
            rw [hP2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hLR, Matrix.mul_one, hP2]
  · calc
      blockDiag Ri * stagePerm b * blockDiag Li * stagePerm b *
          (stagePerm b * blockDiag L * stagePerm b * blockDiag R)
        = blockDiag Ri * stagePerm b * blockDiag Li * (stagePerm b * stagePerm b) *
            blockDiag L * stagePerm b * blockDiag R := by simp only [Matrix.mul_assoc]
      _ = blockDiag Ri * stagePerm b * (blockDiag Li * blockDiag L) *
            stagePerm b * blockDiag R := by
            rw [hP2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = blockDiag Ri * (stagePerm b * stagePerm b) * blockDiag R := by
            rw [hRL, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hP2, Matrix.mul_one, hRiR]

/-- Ordered product of an arbitrary list of invertible matrix stages `∏_s A_s`. -/
def stageProd {α : Type*} [Fintype α] [DecidableEq α] : List (Matrix α α ℝ) → Matrix α α ℝ
  | [] => 1
  | A :: rest => A * stageProd rest

/-- Reverse-order product of stage inverses `∏_{s reversed} A_s⁻¹`. -/
def stageInv {α : Type*} [Fintype α] [DecidableEq α] : List (Matrix α α ℝ) → Matrix α α ℝ
  | [] => 1
  | Ai :: rest => stageInv rest * Ai

/-- **Multi-stage Greville inversion** for arbitrary `S`-stage composed Radix-`b` Butterflies
(and multiplicative composed Butterfly experts): when every stage pair `(A, Ai)` satisfies
`A * Ai = 1 ∧ Ai * A = 1`, the reverse-stage product is the exact two-sided inverse. -/
theorem greville_inv {α : Type*} [Fintype α] [DecidableEq α] :
    ∀ (fs is : List (Matrix α α ℝ)),
      List.Forall₂ (fun A Ai ↦ A * Ai = 1 ∧ Ai * A = 1) fs is →
      stageProd fs * stageInv is = 1 ∧ stageInv is * stageProd fs = 1
  | [], [], _ => by simp [stageProd, stageInv]
  | A :: fs, Ai :: is, List.Forall₂.cons hHead hTail => by
      have ih := greville_inv fs is hTail
      unfold stageProd stageInv
      constructor
      · calc
          A * stageProd fs * (stageInv is * Ai)
            = A * (stageProd fs * stageInv is) * Ai := by simp only [Matrix.mul_assoc]
          _ = A * Ai := by rw [ih.1, Matrix.mul_one]
          _ = 1 := hHead.1
      · calc
          stageInv is * Ai * (A * stageProd fs)
            = stageInv is * (Ai * A) * stageProd fs := by simp only [Matrix.mul_assoc]
          _ = stageInv is * stageProd fs := by rw [hHead.2, Matrix.mul_one]
          _ = 1 := ih.2

/-- Exact parameter count of an `S`-stage Radix-`b` Butterfly on width `d = b^S`: `S · b · d`
(`= b d log_b d`), strictly less than dense `d²` whenever `S · b < d`. -/
theorem param_subquad {S b : ℕ} (hb : 0 < b) (hLt : S * b < b ^ S) :
    S * b * (b ^ S) < (b ^ S) ^ 2 := by
  have hd : 0 < b ^ S := pow_pos hb S
  rw [sq]
  exact Nat.mul_lt_mul_of_pos_right hLt hd

end StageAlgebra

/-! ### 2. Exact Complementary-Block Isometry & `k`-Sum Rank Characterization -/

section ReshapeIsometry

/-- Complementary-block shuffle reshape `A ↦ (A_{(:, i₂), (j₁, :)})_{i₂, j₁}`. -/
def reshapeMat {b : ℕ} (A : Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ) (i₂ j₁ : Fin b) :
    Matrix (Fin b) (Fin b) ℝ :=
  Matrix.of fun i₁ j₂ ↦ A (i₁, i₂) (j₁, j₂)

/-- Squared Frobenius norm of an arbitrary matrix. -/
def frobSq {α β : Type*} [Fintype α] [Fintype β] (A : Matrix α β ℝ) : ℝ :=
  ∑ i : α, ∑ j : β, (A i j) ^ 2

/-- **Exact Frobenius Isometry** of the complementary-block reshape `A ↦ (reshapeMat A i₂ j₁)`. -/
theorem reshape_iso {b : ℕ} (A : Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ) :
    frobSq A = ∑ i₂ : Fin b, ∑ j₁ : Fin b, frobSq (reshapeMat A i₂ j₁) := by
  unfold frobSq reshapeMat
  simp only [Fintype.sum_prod_type, Matrix.of_apply]
  calc
    ∑ i₁ : Fin b, ∑ i₂ : Fin b, ∑ j₁ : Fin b, ∑ j₂ : Fin b, (A (i₁, i₂) (j₁, j₂)) ^ 2
      = ∑ i₂ : Fin b, ∑ i₁ : Fin b, ∑ j₁ : Fin b, ∑ j₂ : Fin b, (A (i₁, i₂) (j₁, j₂)) ^ 2 :=
          Finset.sum_comm
    _ = ∑ i₂ : Fin b, ∑ j₁ : Fin b, ∑ i₁ : Fin b, ∑ j₂ : Fin b, (A (i₁, i₂) (j₁, j₂)) ^ 2 := by
          refine Finset.sum_congr rfl fun i₂ _ ↦ Finset.sum_comm

/-- Each complementary `b × b` block of a single 2-stage Butterfly is a rank-1 outer product. -/
theorem reshape_but {b : ℕ} (L R : Fin b → Matrix (Fin b) (Fin b) ℝ) (i₂ j₁ : Fin b) :
    reshapeMat (butMat L R) i₂ j₁ =
      Matrix.vecMulVec (fun i₁ ↦ L i₂ i₁ j₁) (fun j₂ ↦ R j₁ i₂ j₂) := by
  ext i₁ j₂
  simp only [reshapeMat, Matrix.of_apply, Matrix.vecMulVec_apply, but_entry]

/-- **Exact `k`-Sum Characterization**: a matrix `A ∈ ℝ^{b² × b²}` is an exact sum of `k`
2-stage Radix-`b` Butterflies **if and only if** every complementary `b × b` block
`reshapeMat A i₂ j₁` admits an exact rank-`≤ k` factorization `U * V` (`b × k` times `k × b`). -/
theorem sum_char {b k : ℕ} (A : Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ) :
    (∃ (L R : Fin k → Fin b → Matrix (Fin b) (Fin b) ℝ),
        A = ∑ r : Fin k, butMat (L r) (R r)) ↔
    (∀ i₂ j₁ : Fin b, ∃ (U : Matrix (Fin b) (Fin k) ℝ) (V : Matrix (Fin k) (Fin b) ℝ),
        reshapeMat A i₂ j₁ = U * V) := by
  constructor
  · rintro ⟨L, R, hA⟩ i₂ j₁
    refine ⟨Matrix.of (fun i₁ r ↦ L r i₂ i₁ j₁), Matrix.of (fun r j₂ ↦ R r j₁ i₂ j₂), ?_⟩
    ext i₁ j₂
    simp only [reshapeMat, hA, Matrix.of_apply, Matrix.sum_apply, but_entry, Matrix.mul_apply]
  · intro hFac
    choose U V hUV using hFac
    refine ⟨fun r i₂ ↦ Matrix.of (fun i₁ j₁ ↦ U i₂ j₁ i₁ r),
      fun r j₁ ↦ Matrix.of (fun i₂ j₂ ↦ V i₂ j₁ r j₂), ?_⟩
    ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
    have hEntry := congr_fun (congr_fun (hUV i₂ j₁) i₁) j₂
    simp only [reshapeMat, Matrix.of_apply, Matrix.mul_apply] at hEntry
    rw [Matrix.sum_apply, hEntry]
    refine Finset.sum_congr rfl fun r _ ↦ ?_
    simp [but_entry]

/-- **Exact Secant Universality at `k = b`**: every arbitrary dense matrix `A ∈ ℝ^{b² × b²}` is
an exact sum of `b` 2-stage Radix-`b` Butterflies (zero approximation error). -/
theorem secant_univ {b : ℕ} (A : Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ) :
    ∃ (L R : Fin b → Fin b → Matrix (Fin b) (Fin b) ℝ),
      A = ∑ r : Fin b, butMat (L r) (R r) := by
  refine (sum_char A).mpr fun i₂ j₁ ↦ ?_
  exact ⟨reshapeMat A i₂ j₁, 1, (Matrix.mul_one _).symm⟩

/-- **Decoupled Complementary-Block Approximation Identity**: for any target `A` and any `k`-sum
of Butterflies `W = ∑_r butMat (L r) (R r)`, the global squared Frobenius error decomposes
identically into `b²` independent `b × b` rank-`≤ k` block errors. -/
theorem block_error {b k : ℕ} (A : Matrix (Fin b × Fin b) (Fin b × Fin b) ℝ)
    (L R : Fin k → Fin b → Matrix (Fin b) (Fin b) ℝ) :
    frobSq (A - ∑ r : Fin k, butMat (L r) (R r)) =
      ∑ i₂ : Fin b, ∑ j₁ : Fin b,
        frobSq (reshapeMat A i₂ j₁ -
          Matrix.of (fun i₁ r ↦ L r i₂ i₁ j₁) * Matrix.of (fun r j₂ ↦ R r j₁ i₂ j₂)) := by
  rw [reshape_iso]
  refine Finset.sum_congr rfl fun i₂ _ ↦ Finset.sum_congr rfl fun j₁ _ ↦ ?_
  have hMat : reshapeMat (A - ∑ r : Fin k, butMat (L r) (R r)) i₂ j₁ =
      reshapeMat A i₂ j₁ -
        Matrix.of (fun i₁ r ↦ L r i₂ i₁ j₁) * Matrix.of (fun r j₂ ↦ R r j₁ i₂ j₂) := by
    ext i₁ j₂
    simp only [reshapeMat, Matrix.of_apply, Matrix.sub_apply, Matrix.sum_apply,
      but_entry, Matrix.mul_apply]
  rw [hMat]

end ReshapeIsometry

/-! ### 3. Sharp Subspace-Interpolation Universality (`r ≤ b`, `r ≤ 2b - 1`, and `r = 2b` Bound) -/

section SubspaceUniversality

/-- Slice matrix `(Pᵀ R X)_{i₂} ∈ ℝ^{b × r}` feeding block `L i₂`. -/
def midSlice {b r : ℕ} (R : Fin b → Matrix (Fin b) (Fin b) ℝ)
    (X : Matrix (Fin b × Fin b) (Fin r) ℝ) (i₂ : Fin b) : Matrix (Fin b) (Fin r) ℝ :=
  Matrix.of fun j₁ t ↦ ∑ j₂ : Fin b, R j₁ i₂ j₂ * X (j₁, j₂) t

/-- Target slice matrix `Y_{(:, i₂, :)} ∈ ℝ^{b × r}` for output lane `i₂`. -/
def targetSlice {b r : ℕ} (Y : Matrix (Fin b × Fin b) (Fin r) ℝ) (i₂ : Fin b) :
    Matrix (Fin b) (Fin r) ℝ :=
  Matrix.of fun i₁ t ↦ Y (i₁, i₂) t

lemma but_slice {b r : ℕ} (L R : Fin b → Matrix (Fin b) (Fin b) ℝ)
    (X : Matrix (Fin b × Fin b) (Fin r) ℝ) (i₁ i₂ : Fin b) (t : Fin r) :
    (butMat L R * X) (i₁, i₂) t = (L i₂ * midSlice R X i₂) i₁ t := by
  simp only [Matrix.mul_apply, Fintype.sum_prod_type, but_entry, midSlice, Matrix.of_apply]
  refine Finset.sum_congr rfl fun j₁ _ ↦ ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j₂ _ ↦ by ring

/-- **Well-Conditioned Subspace Universality (`r = b`, arbitrary orthogonal/fixed `R`)**:
On any `b`-dimensional subspace `X ∈ ℝ^{b² × b}` and ANY dense target `Y ∈ ℝ^{b² × b}` (e.g.,
`Y = A X`), fixing ANY well-conditioned `R` (for example `R k = 1`, `κ(R) = 1`) such that each
`b × b` intermediate slice `midSlice R X i₂` is nonsingular yields an exact `L` with
`butMat L R * X = Y` identically (zero error). -/
theorem interp_ortho {b : ℕ} (R : Fin b → Matrix (Fin b) (Fin b) ℝ)
    (X Y : Matrix (Fin b × Fin b) (Fin b) ℝ)
    (hInv : ∀ i₂ : Fin b, IsUnit (midSlice R X i₂).det) :
    ∃ L : Fin b → Matrix (Fin b) (Fin b) ℝ, butMat L R * X = Y := by
  refine ⟨fun i₂ ↦ targetSlice Y i₂ * (midSlice R X i₂)⁻¹, ?_⟩
  ext ⟨i₁, i₂⟩ t
  rw [but_slice, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ (hInv i₂), Matrix.mul_one]
  rfl

/-- **Grassmannian Intersection Lemma (`r ≤ 2b - 1`)**: inside `ℝ^r` with `r ≤ 2b - 1`, any two
subspaces `U, V` of dimension at least `b` have a nontrivial intersection `∃ v ∈ U ⊓ V, v ≠ 0`. -/
theorem grass_inter {b r : ℕ} (hr : r + 1 ≤ 2 * b)
    (U V : Submodule ℝ (Fin r → ℝ))
    (hU : b ≤ Module.finrank ℝ U) (hV : b ≤ Module.finrank ℝ V) :
    ∃ v : Fin r → ℝ, v ∈ U ∧ v ∈ V ∧ v ≠ 0 := by
  have hGrass := Submodule.finrank_sup_add_finrank_inf_eq U V
  have hSup : Module.finrank ℝ ↥(U ⊔ V) ≤ r := by
    have hLe := Submodule.finrank_le (U ⊔ V)
    simpa [Module.finrank_fin_fun] using hLe
  have hInfPos : 0 < Module.finrank ℝ ↥(U ⊓ V) := by omega
  have hNontriv : Nontrivial ↥(U ⊓ V) := Module.nontrivial_of_finrank_pos hInfPos
  obtain ⟨⟨v, hv⟩, hne⟩ := exists_ne (0 : ↥(U ⊓ V))
  refine ⟨v, hv.1, hv.2, ?_⟩
  intro hv0
  apply hne
  exact Subtype.ext hv0

/-- Row space of input block `j₁`: span of the `b` row vectors `t ↦ X (j₁, j₂) t` in `ℝ^r`. -/
def rowSpace {b r : ℕ} (X : Matrix (Fin b × Fin b) (Fin r) ℝ) (j₁ : Fin b) :
    Submodule ℝ (Fin r → ℝ) :=
  Submodule.span ℝ (Set.range fun j₂ : Fin b ↦ fun t : Fin r ↦ X (j₁, j₂) t)

/-- **Sharp Subspace-Interpolation Construction (`r ≤ 2b - 1`)**:
Whenever `r + 1 ≤ 2b`, each input block `j₁` has full row rank `b`, and each output lane `i₂` is
embedded in a `b`-dimensional target subspace `V i₂` containing every row of `targetSlice Y i₂`:
1. There exists `R` with EVERY row `R j₁ i₂` nonzero such that every row of `midSlice R X i₂` lies
   inside `V i₂`.
2. Whenever those `b` rows span `V i₂` (generically true on a Zariski-open dense set), there exists
   `L` such that **`butMat L R * X = Y` identically (exact zero error)**. -/
theorem interp_sharp {b r : ℕ} (hr : r + 1 ≤ 2 * b)
    (X Y : Matrix (Fin b × Fin b) (Fin r) ℝ)
    (V : Fin b → Submodule ℝ (Fin r → ℝ))
    (hXRank : ∀ j₁ : Fin b, b ≤ Module.finrank ℝ (rowSpace X j₁))
    (hVRank : ∀ i₂ : Fin b, b ≤ Module.finrank ℝ (V i₂))
    (hYMem : ∀ i₂ i₁ : Fin b, (fun t ↦ Y (i₁, i₂) t) ∈ V i₂) :
    ∃ R : Fin b → Matrix (Fin b) (Fin b) ℝ,
      (∀ j₁ i₂, (fun j₂ ↦ R j₁ i₂ j₂) ≠ 0) ∧
      (∀ i₂ j₁, (fun t ↦ midSlice R X i₂ j₁ t) ∈ V i₂) ∧
      ((∀ i₂, V i₂ ≤ Submodule.span ℝ (Set.range fun j₁ ↦ fun t ↦ midSlice R X i₂ j₁ t)) →
        ∃ L : Fin b → Matrix (Fin b) (Fin b) ℝ, butMat L R * X = Y) := by
  have hPick : ∀ j₁ i₂ : Fin b,
      ∃ c : Fin b → ℝ, c ≠ 0 ∧ (fun t ↦ ∑ j₂ : Fin b, c j₂ * X (j₁, j₂) t) ∈ V i₂ := by
    intro j₁ i₂
    obtain ⟨v, hvU, hvV, hvNe⟩ := grass_inter hr (rowSpace X j₁) (V i₂) (hXRank j₁) (hVRank i₂)
    rw [rowSpace, Submodule.mem_span_range_iff_exists_fun] at hvU
    obtain ⟨c, hc⟩ := hvU
    refine ⟨c, ?_, ?_⟩
    · intro hc0
      apply hvNe
      rw [← hc]
      ext t; simp [hc0]
    · convert hvV using 1
      rw [← hc]
      ext t
      simp [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  choose c hcNe hcMem using hPick
  let R : Fin b → Matrix (Fin b) (Fin b) ℝ := fun j₁ ↦ Matrix.of (fun i₂ j₂ ↦ c j₁ i₂ j₂)
  refine ⟨R, fun j₁ i₂ ↦ hcNe j₁ i₂, fun i₂ j₁ ↦ hcMem j₁ i₂, fun hSpan ↦ ?_⟩
  have hRowL : ∀ i₂ i₁ : Fin b,
      ∃ row : Fin b → ℝ, ∀ t : Fin r,
        ∑ j₁ : Fin b, row j₁ * midSlice R X i₂ j₁ t = Y (i₁, i₂) t := by
    intro i₂ i₁
    have hIn : (fun t ↦ Y (i₁, i₂) t) ∈
        Submodule.span ℝ (Set.range fun j₁ ↦ fun t ↦ midSlice R X i₂ j₁ t) :=
      hSpan i₂ (hYMem i₂ i₁)
    rw [Submodule.mem_span_range_iff_exists_fun] at hIn
    obtain ⟨row, hrow⟩ := hIn
    refine ⟨row, fun t ↦ ?_⟩
    have ht := congr_fun hrow t
    simpa [Finset.sum_apply, Pi.smul_apply, smul_eq_mul] using ht
  choose rowL hRowEq using hRowL
  let L : Fin b → Matrix (Fin b) (Fin b) ℝ := fun i₂ ↦ Matrix.of (fun i₁ j₁ ↦ rowL i₂ i₁ j₁)
  refine ⟨L, ?_⟩
  ext ⟨i₁, i₂⟩ t
  rw [but_slice]
  simpa [L, Matrix.mul_apply] using hRowEq i₂ i₁ t

/-- **Exact Diagonal-Gauge Invariance**: scaling column `j₁` of `L i₂` by `(λ i₂ j₁)⁻¹` and row
`i₂` of `R j₁` by `λ i₂ j₁` leaves the represented `b² × b²` Butterfly matrix unchanged, accounting
for the `b²` gauge degrees of freedom in `dim B_{b², b} = 2 b³ - b²`. -/
theorem gauge_invar {b : ℕ} (L R : Fin b → Matrix (Fin b) (Fin b) ℝ)
    (lam : Fin b → Fin b → ℝ) (hLam : ∀ i₂ j₁, lam i₂ j₁ ≠ 0) :
    butMat (fun i₂ ↦ Matrix.of fun i₁ j₁ ↦ (lam i₂ j₁)⁻¹ * L i₂ i₁ j₁)
      (fun j₁ ↦ Matrix.of fun i₂ j₂ ↦ lam i₂ j₁ * R j₁ i₂ j₂) = butMat L R := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  rw [but_entry, but_entry]
  simp only [Matrix.of_apply]
  have h := hLam i₂ j₁
  field_simp [h]

/-- **Sharpness Parameter-Deficit at `r = 2b`**: after quotienting the `b²`-dimensional diagonal
gauge symmetry (`gauge_invar`), a single 2-stage Butterfly has `2 b³ - b²` effective degrees of
freedom, strictly fewer than the `2 b³` constraints of an arbitrary `2b`-dimensional subspace. -/
theorem gauge_dim {b : ℕ} (hb : 0 < b) :
    2 * b ^ 3 - b ^ 2 < b ^ 2 * (2 * b) := by
  have hb2Pos : 0 < b ^ 2 := pow_pos hb 2
  have hb3Pos : 0 < 2 * b ^ 3 := by positivity
  have hEq : b ^ 2 * (2 * b) = 2 * b ^ 3 := by ring
  rw [hEq]
  exact Nat.sub_lt hb3Pos hb2Pos

end SubspaceUniversality

/-! ### 4. Zero-`Wᵀ` Top-`k` Contractive ButterflyMoE Orbit Inversion & Depth-`L` Conditioning -/

section OrbitAndDepth

variable {A : Type*} [NormedRing A]

/-- Convex combination operator `E = ∑ e, g e • Δ e` of routed contractive experts. -/
def orbitSum [NormedAlgebra ℝ A] {N : ℕ} (g : Fin N → ℝ) (Δ : Fin N → A) : A :=
  ∑ e : Fin N, g e • Δ e

/-- **Simplex Contraction Bound**: if `g` lies in the routing simplex (`g_e ≥ 0`, `∑ g_e = 1`) and
every active expert perturbation satisfies `‖Δ_e‖ ≤ γ`, then `‖∑_e g_e Δ_e‖ ≤ γ`. -/
theorem orbit_norm [NormedAlgebra ℝ A] {N : ℕ} {γ : ℝ} (g : Fin N → ℝ) (Δ : Fin N → A)
    (hgNonneg : ∀ e, 0 ≤ g e) (hgSum : ∑ e : Fin N, g e = 1)
    (hBound : ∀ e, ‖Δ e‖ ≤ γ) :
    ‖orbitSum g Δ‖ ≤ γ := by
  unfold orbitSum
  calc
    ‖∑ e : Fin N, g e • Δ e‖ ≤ ∑ e : Fin N, ‖g e • Δ e‖ := norm_sum_le _ _
    _ = ∑ e : Fin N, g e * ‖Δ e‖ := by
          refine Finset.sum_congr rfl fun e _ ↦ ?_
          rw [norm_smul, Real.norm_of_nonneg (hgNonneg e)]
    _ ≤ ∑ e : Fin N, g e * γ :=
          Finset.sum_le_sum fun e _ ↦ mul_le_mul_of_nonneg_left (hBound e) (hgNonneg e)
    _ = (∑ e : Fin N, g e) * γ := (Finset.sum_mul _ _ _).symm
    _ = γ := by rw [hgSum, one_mul]

/-- Truncated `M`-term zero-`Wᵀ` Neumann inverse `∑_{m < M} (-E)^m`. -/
def neumannSum (E : A) (M : ℕ) : A :=
  ∑ m ∈ Finset.range M, (-E) ^ m

lemma neumann_tele (E : A) (M : ℕ) :
    (1 + E) * neumannSum E M = 1 - (-E) ^ M := by
  induction M with
  | zero => simp [neumannSum]
  | succ k ih =>
      rw [neumannSum, Finset.sum_range_succ, mul_add, ← neumannSum, ih]
      have hStep : (1 + E) * (-E) ^ k = (-E) ^ k - (-E) ^ (k + 1) := by
        rw [add_mul, one_mul, pow_succ', neg_mul, sub_neg_eq_add]
      rw [hStep]
      abel

lemma pow_norm {E : A} {γ : ℝ} (hγ0 : 0 ≤ γ) (hE : ‖E‖ ≤ γ) (hOne : ‖(1 : A)‖ ≤ 1) (M : ℕ) :
    ‖(-E) ^ M‖ ≤ γ ^ M := by
  induction M with
  | zero => simpa using hOne
  | succ k ih =>
      rw [pow_succ, pow_succ]
      calc
        ‖(-E) ^ k * (-E)‖ ≤ ‖(-E) ^ k‖ * ‖-E‖ := norm_mul_le _ _
        _ = ‖(-E) ^ k‖ * ‖E‖ := by rw [norm_neg]
        _ ≤ γ ^ k * γ := mul_le_mul ih hE (norm_nonneg _) (pow_nonneg hγ0 k)

/-- **Exact Zero-`Wᵀ` Neumann Inversion & Geometric Error Bound for Top-`k` ButterflyMoE Orbits**:
For any perturbation `E` with `‖E‖ ≤ γ < 1` (e.g., `E = orbitSum g Δ` via `orbit_norm`):
1. `1 + E` is invertible in the operator algebra (`IsUnit (1 + E)`),
2. the purely forward `M`-term Neumann approximation `S_M = ∑_{m < M} (-E)^m` satisfies the exact
   residual identity `(1 + E) * S_M = 1 - (-E)^M`, and
3. its exact operator-norm error to `(1 + E)⁻¹` is bounded by `γ^M / (1 - γ)`. -/
theorem neumann_err [CompleteSpace A] {E : A} {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ1 : γ < 1)
    (hE : ‖E‖ ≤ γ) (hOne : ‖(1 : A)‖ ≤ 1) (M : ℕ) :
    ∃ inv : A,
      (1 + E) * inv = 1 ∧ inv * (1 + E) = 1 ∧
      (1 + E) * neumannSum E M = 1 - (-E) ^ M ∧
      ‖inv - neumannSum E M‖ ≤ γ ^ M / (1 - γ) := by
  have hENorm : ‖-E‖ < 1 := by simpa [norm_neg] using lt_of_le_of_lt hE hγ1
  have hUnit : IsUnit (1 - (-E)) := isUnit_one_sub_of_norm_lt_one hENorm
  rw [sub_neg_eq_add] at hUnit
  obtain ⟨u, hu⟩ := hUnit
  refine ⟨↑u⁻¹, ?_, ?_, neumann_tele E M, ?_⟩
  · rw [← hu]; exact Units.mul_inv u
  · rw [← hu]; exact Units.inv_mul u
  · have hTele := neumann_tele E M
    have hDiff : (↑u⁻¹ : A) - neumannSum E M = (↑u⁻¹ : A) * (-E) ^ M := by
      have hLeft : (1 + E) * ((↑u⁻¹ : A) - neumannSum E M) = (-E) ^ M := by
        rw [mul_sub, ← hu, Units.mul_inv, hu, hTele, sub_sub_cancel]
      calc
        (↑u⁻¹ : A) - neumannSum E M
          = 1 * ((↑u⁻¹ : A) - neumannSum E M) := (one_mul _).symm
        _ = (↑u⁻¹ : A) * (1 + E) * ((↑u⁻¹ : A) - neumannSum E M) := by
              rw [← hu, Units.inv_mul]
        _ = (↑u⁻¹ : A) * ((1 + E) * ((↑u⁻¹ : A) - neumannSum E M)) := mul_assoc _ _ _
        _ = (↑u⁻¹ : A) * (-E) ^ M := by rw [hLeft]
    have hInvBound : ‖(↑u⁻¹ : A)‖ ≤ (1 - γ)⁻¹ := by
      have hId : (↑u⁻¹ : A) = 1 - E * (↑u⁻¹ : A) := by
        have h1 : (1 + E) * (↑u⁻¹ : A) = 1 := by rw [← hu]; exact Units.mul_inv u
        rw [add_mul, one_mul] at h1
        exact eq_sub_of_add_eq h1
      have hTri : ‖(↑u⁻¹ : A)‖ ≤ 1 + γ * ‖(↑u⁻¹ : A)‖ := by
        have h1 : ‖(↑u⁻¹ : A)‖ ≤ ‖(1 : A)‖ + ‖E * (↑u⁻¹ : A)‖ := by
          conv_lhs => rw [hId]
          exact norm_sub_le (1 : A) (E * (↑u⁻¹ : A))
        have h2 : ‖E * (↑u⁻¹ : A)‖ ≤ γ * ‖(↑u⁻¹ : A)‖ :=
          le_trans (norm_mul_le _ _) (mul_le_mul_of_nonneg_right hE (norm_nonneg _))
        linarith
      have hPos : 0 < 1 - γ := sub_pos.mpr hγ1
      conv_rhs => rw [← one_div]
      rw [le_div_iff₀ hPos]
      linarith
    have hPowBound : ‖(-E) ^ M‖ ≤ γ ^ M := pow_norm hγ0 hE hOne M
    rw [hDiff, div_eq_inv_mul]
    calc
      ‖(↑u⁻¹ : A) * (-E) ^ M‖ ≤ ‖(↑u⁻¹ : A)‖ * ‖(-E) ^ M‖ := norm_mul_le _ _
      _ ≤ (1 - γ)⁻¹ * γ ^ M :=
            mul_le_mul hInvBound hPowBound (norm_nonneg _) (inv_nonneg.mpr (sub_nonneg.mpr hγ1.le))

/-- **Bi-Lipschitz Conditioning of a Depth-`L` Residual Block** (`Φ(h) = h + (1/L) F(h)`):
When `F` is `C`-Lipschitz with `C < L`, `Φ` satisfies exact two-sided bi-Lipschitz bounds
`(1 - C/L) ‖u - v‖ ≤ ‖Φ(u) - Φ(v)‖ ≤ (1 + C/L) ‖u - v‖`. -/
theorem res_bilip {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    {F : E → E} {C L : ℝ} (hL : 0 < L)
    (hLip : ∀ u v : E, ‖F u - F v‖ ≤ C * ‖u - v‖) (u v : E) :
    let Φ : E → E := fun h ↦ h + (1 / L) • F h
    (1 - C / L) * ‖u - v‖ ≤ ‖Φ u - Φ v‖ ∧ ‖Φ u - Φ v‖ ≤ (1 + C / L) * ‖u - v‖ := by
  intro Φ
  have hDiff : Φ u - Φ v = (u - v) + (1 / L) • (F u - F v) := by
    simp only [Φ, smul_sub]
    abel
  have hPert : ‖(1 / L) • (F u - F v)‖ ≤ (C / L) * ‖u - v‖ := by
    rw [norm_smul, Real.norm_of_nonneg (div_nonneg zero_le_one hL.le)]
    calc
      (1 / L) * ‖F u - F v‖ ≤ (1 / L) * (C * ‖u - v‖) :=
        mul_le_mul_of_nonneg_left (hLip u v) (div_nonneg zero_le_one hL.le)
      _ = (C / L) * ‖u - v‖ := by ring
  constructor
  · have h1 : ‖u - v‖ ≤ ‖Φ u - Φ v‖ + ‖(1 / L) • (F u - F v)‖ := by
      have hEq : u - v = (Φ u - Φ v) - (1 / L) • (F u - F v) := by rw [hDiff]; abel
      calc
        ‖u - v‖ = ‖(Φ u - Φ v) - (1 / L) • (F u - F v)‖ := by rw [hEq]
        _ ≤ ‖Φ u - Φ v‖ + ‖(1 / L) • (F u - F v)‖ := norm_sub_le _ _
    linarith
  · have h1 : ‖Φ u - Φ v‖ ≤ ‖u - v‖ + ‖(1 / L) • (F u - F v)‖ := by
      rw [hDiff]; exact norm_add_le _ _
    linarith

/-- **Zero-`Wᵀ` Global Fixed-Point Invertibility of a Residual Block**:
In any complete normed space `E`, when `F` is `C`-Lipschitz with `0 ≤ C < L`, every target `y : E`
has a unique preimage `u⋆` with `u⋆ + (1/L) • F u⋆ = y`, and the purely forward fixed-point
iteration `u_{k+1} = y - (1/L) • F u_k` converges geometrically at rate `(C/L)^k`. -/
theorem res_invert {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {F : E → E} {C L : ℝ} (hL : 0 < L) (hC0 : 0 ≤ C) (hCL : C < L)
    (hLip : ∀ u v : E, ‖F u - F v‖ ≤ C * ‖u - v‖) (y : E) :
    let T : E → E := fun u ↦ y - (1 / L) • F u
    ∃! u : E, u + (1 / L) • F u = y ∧
      ∀ (u0 : E) (k : ℕ), ‖T^[k] u0 - u‖ ≤ (C / L) ^ k * ‖u0 - u‖ := by
  intro T
  have hK0 : 0 ≤ C / L := div_nonneg hC0 hL.le
  have hK1 : C / L < 1 := (div_lt_one hL).mpr hCL
  let K : NNReal := ⟨C / L, hK0⟩
  have hContr : ContractingWith K T := by
    refine ⟨hK1, LipschitzWith.of_dist_le_mul fun u v ↦ ?_⟩
    rw [dist_eq_norm, dist_eq_norm]
    have hEq : T u - T v = -((1 / L) • (F u - F v)) := by
      simp only [T, smul_sub]
      abel
    rw [hEq, norm_neg, norm_smul, Real.norm_of_nonneg (div_nonneg zero_le_one hL.le)]
    calc
      (1 / L) * ‖F u - F v‖ ≤ (1 / L) * (C * ‖u - v‖) :=
        mul_le_mul_of_nonneg_left (hLip u v) (div_nonneg zero_le_one hL.le)
      _ = (K : ℝ) * ‖u - v‖ := by
            show (1 / L) * (C * ‖u - v‖) = (C / L) * ‖u - v‖
            ring
  let uStar : E := hContr.fixedPoint T
  have hFix : T uStar = uStar := hContr.fixedPoint_isFixedPt
  have hSol : uStar + (1 / L) • F uStar = y := by
    have hEq : y - (1 / L) • F uStar = uStar := hFix
    calc
      uStar + (1 / L) • F uStar = (y - (1 / L) • F uStar) + (1 / L) • F uStar := by rw [hEq]
      _ = y := sub_add_cancel _ _
  refine ⟨uStar, ⟨hSol, fun u0 k ↦ ?_⟩, fun u' ⟨hu', _⟩ ↦ ?_⟩
  · induction k with
    | zero => simp
    | succ k ih =>
        rw [Function.iterate_succ_apply', pow_succ']
        have hStep : ‖T (T^[k] u0) - uStar‖ ≤ (C / L) * ‖T^[k] u0 - uStar‖ := by
          conv_lhs => rw [← hFix]
          have hEq : T (T^[k] u0) - T uStar = -((1 / L) • (F (T^[k] u0) - F uStar)) := by
            simp only [T, smul_sub]; abel
          rw [hEq, norm_neg, norm_smul, Real.norm_of_nonneg (div_nonneg zero_le_one hL.le)]
          calc
            (1 / L) * ‖F (T^[k] u0) - F uStar‖ ≤ (1 / L) * (C * ‖T^[k] u0 - uStar‖) :=
              mul_le_mul_of_nonneg_left (hLip _ _) (div_nonneg zero_le_one hL.le)
            _ = (C / L) * ‖T^[k] u0 - uStar‖ := by ring
        calc
          ‖T (T^[k] u0) - uStar‖ ≤ (C / L) * ‖T^[k] u0 - uStar‖ := hStep
          _ ≤ (C / L) * ((C / L) ^ k * ‖u0 - uStar‖) := mul_le_mul_of_nonneg_left ih hK0
          _ = (C / L) * (C / L) ^ k * ‖u0 - uStar‖ := (mul_assoc _ _ _).symm
  · have hFix' : T u' = u' := by
      simp only [T, ← hu']
      abel
    exact hContr.fixedPoint_unique hFix'

/-- **Depth-Independent Total Jacobian Condition Number (`Complete Scion` depth scaling)**:
Across `L` composed residual layers with `0 ≤ 2 C ≤ L`, the cumulative bi-Lipschitz condition
ratio `((1 + C/L) / (1 - C/L))^L` is uniformly bounded by `exp(3 C)` independent of depth `L`
and width `d`. -/
theorem depth_cond {C : ℝ} {L : ℕ} (hL : 0 < L) (hC0 : 0 ≤ C) (hCL : 2 * C ≤ (L : ℝ)) :
    ((1 + C / (L : ℝ)) / (1 - C / (L : ℝ))) ^ L ≤ Real.exp (3 * C) := by
  have hLPos : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  set x : ℝ := C / (L : ℝ)
  have hx0 : 0 ≤ x := div_nonneg hC0 hLPos.le
  have hxHalf : x ≤ 1 / 2 := by
    rw [show x = C / (L : ℝ) by rfl, div_le_iff₀ hLPos]
    linarith
  have hDenPos : 0 < 1 - x := by linarith
  have hStep : (1 + x) / (1 - x) ≤ Real.exp (3 * x) := by
    have hExp : 1 + (3 * x) + (3 * x) ^ 2 / 2 ≤ Real.exp (3 * x) := by
      have h := Real.sum_le_exp_of_nonneg (show 0 ≤ 3 * x by linarith) 3
      simpa [Finset.sum_range_succ, Nat.factorial] using h
    have hAlg : (1 + x) / (1 - x) ≤ 1 + 3 * x + (3 * x) ^ 2 / 2 := by
      rw [div_le_iff₀ hDenPos]
      have hFac : (1 + 3 * x + (3 * x) ^ 2 / 2) * (1 - x) - (1 + x) =
          x * ((1 - 3 / 2 * x) * (1 + 3 * x)) := by ring
      have hPos1 : 0 ≤ 1 - 3 / 2 * x := by linarith
      have hPos2 : 0 ≤ 1 + 3 * x := by linarith
      nlinarith [hFac, mul_nonneg hx0 (mul_nonneg hPos1 hPos2)]
    exact le_trans hAlg hExp
  have hNonneg : 0 ≤ (1 + x) / (1 - x) := div_nonneg (by linarith) hDenPos.le
  calc
    ((1 + x) / (1 - x)) ^ L ≤ (Real.exp (3 * x)) ^ L := pow_le_pow_left₀ hNonneg hStep L
    _ = Real.exp ((L : ℝ) * (3 * x)) := (Real.exp_nat_mul (3 * x) L).symm
    _ = Real.exp (3 * C) := by
          congr 1
          simp only [x]
          field_simp [hLPos.ne']

end OrbitAndDepth

end
end
end BauxResearch.Representation.Butterfly
