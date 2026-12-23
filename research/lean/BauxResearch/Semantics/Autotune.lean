import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.Order.Floor.Semiring
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.SplitIfs
import BauxResearch.Optimization.EnnCommit
import BauxResearch.Semantics.Dispatch

/-!
# Hardware-feasible autotuning, dependent decoding, and guarded online commit

This module formalizes the core soundness properties of BAUX's online autotuner:
- **ATF dependent chain-of-trees tile decoding** (`decode_tile`, `decode_discrete`):
  sequential dependent intervals `(bm, bn, bk, stages)` guarantee positivity, MMA alignment
  divisibility (`16 ∣ bm`, `8 ∣ bn`, `16 ∣ bk`), exact shared-memory budget soundness, ceiling-tile
  coverage completeness, and `u32` no-wrap tile spans.
- **BPANN `(N, D)` dependent threshold decoding** (`decodeBpann`):
  arbitrary dataset dimensions and continuous coordinates decode to valid index, search-band, and
  pending-flush thresholds (`3 ≤ indexMax`, `0 < exhaustiveLimit ≤ skipLimit`,
  `0 < softThreshold ≤ hardThreshold`).
- **Guarded online autotune commit** (`autotuneCommit`):
  reuses `BauxResearch.Optimization.EnnCommit.objectiveCommit` on the weighted median/tail latency
  objective `p50 + tailWeight * tail`, establishing monotonicity, noise-rejection stability, strict
  progress on accepted promotions, and multi-step sequence safety.
- **Log-scale `(N, D)` context bucketing** (`contextBucket`):
  `Nat.log2` bucketing is monotone in both workload dimensions and partitions positive sizes into
  exact dyadic octaves.
-/

namespace BauxResearch.Semantics.Autotune

open BauxResearch.Optimization

section IntervalSelection

/-- Clamp an arbitrary real coordinate into the unit interval `[0, 1]`. -/
def clampUnit (u : ℝ) : ℝ := max 0 (min 1 u)

/-- `clampUnit u` always lies in `[0, 1]`. -/
theorem clamp_bounds (u : ℝ) : 0 ≤ clampUnit u ∧ clampUnit u ≤ 1 := by
  unfold clampUnit
  constructor
  · exact le_max_left 0 _
  · exact max_le (by norm_num) (min_le_left 1 u)

/-- Computable discrete interval selector into `[lo, hi]` when `lo ≤ hi`, clamping at `lo`
if `hi < lo`. -/
def pickNat (lo hi idx : ℕ) : ℕ :=
  lo + min (hi - lo) idx

/-- `pickNat` never returns less than `lo`. -/
theorem pick_ge (lo hi idx : ℕ) : lo ≤ pickNat lo hi idx := by
  unfold pickNat
  omega

/-- `pickNat` never exceeds `hi` whenever `lo ≤ hi`. -/
theorem pick_le (lo hi idx : ℕ) (h : lo ≤ hi) : pickNat lo hi idx ≤ hi := by
  unfold pickNat
  omega

/-- `pickNat` stays inside `[lo, hi]` whenever `lo ≤ hi`. -/
theorem pick_mem (lo hi idx : ℕ) (h : lo ≤ hi) :
    lo ≤ pickNat lo hi idx ∧ pickNat lo hi idx ≤ hi :=
  ⟨pick_ge lo hi idx, pick_le lo hi idx h⟩

/-- `pickNat` is monotone in its discrete index. -/
theorem pick_mono (lo hi : ℕ) {i j : ℕ} (hij : i ≤ j) :
    pickNat lo hi i ≤ pickNat lo hi j := by
  unfold pickNat
  omega

/-- Continuous-to-discrete interval selector mapping an arbitrary real coordinate `u` into
`[lo, hi]` via unit clamping and floor quantization. -/
noncomputable def chooseNat (lo hi : ℕ) (u : ℝ) : ℕ :=
  pickNat lo hi ⌊clampUnit u * ((hi - lo : ℕ) : ℝ)⌋₊

/-- `chooseNat` never returns less than `lo`. -/
theorem choose_ge (lo hi : ℕ) (u : ℝ) : lo ≤ chooseNat lo hi u :=
  pick_ge lo hi _

/-- `chooseNat` never exceeds `hi` whenever `lo ≤ hi`. -/
theorem choose_le (lo hi : ℕ) (u : ℝ) (h : lo ≤ hi) : chooseNat lo hi u ≤ hi :=
  pick_le lo hi _ h

/-- `chooseNat` stays inside `[lo, hi]` whenever `lo ≤ hi`. -/
theorem choose_mem (lo hi : ℕ) (u : ℝ) (h : lo ≤ hi) :
    lo ≤ chooseNat lo hi u ∧ chooseNat lo hi u ≤ hi :=
  pick_mem lo hi _ h

/-- `chooseNat` surjects onto every integer in `[lo, hi]` from unit coordinates `[0, 1]`. -/
theorem choose_surj (lo hi k : ℕ) (hlo : lo ≤ k) (hhi : k ≤ hi) :
    ∃ u : ℝ, 0 ≤ u ∧ u ≤ 1 ∧ chooseNat lo hi u = k := by
  by_cases hEq : hi = lo
  · refine ⟨0, le_refl 0, by norm_num, ?_⟩
    unfold chooseNat pickNat
    omega
  · have hSpanPos : (0 : ℝ) < ((hi - lo : ℕ) : ℝ) := by
      exact_mod_cast (show 0 < hi - lo by omega)
    let u : ℝ := ((k - lo : ℕ) : ℝ) / ((hi - lo : ℕ) : ℝ)
    have hu0 : 0 ≤ u := div_nonneg (Nat.cast_nonneg _) (le_of_lt hSpanPos)
    have hu1 : u ≤ 1 := by
      rw [div_le_one hSpanPos]
      exact_mod_cast (show k - lo ≤ hi - lo by omega)
    refine ⟨u, hu0, hu1, ?_⟩
    have hClamp : clampUnit u = u := by
      unfold clampUnit
      rw [min_eq_right hu1, max_eq_right hu0]
    have hProd : clampUnit u * ((hi - lo : ℕ) : ℝ) = ((k - lo : ℕ) : ℝ) := by
      rw [hClamp]
      exact div_mul_cancel₀ _ (ne_of_gt hSpanPos)
    unfold chooseNat pickNat
    rw [hProd, Nat.floor_natCast]
    omega

end IntervalSelection

section GemmTileDecoder

/-- Hardware capacity profile governing shared memory, warp width, and scalar element size. -/
structure HardwareCaps where
  smemCap : ℕ
  warpSize : ℕ
  elemBytes : ℕ
  deriving Repr, DecidableEq

/-- Decoded GEMM threadblock tile shape and software-pipeline stage count. -/
structure GemmTile where
  bm : ℕ
  bn : ℕ
  bk : ℕ
  stages : ℕ
  deriving Repr, DecidableEq

/-- Arbitrary continuous optimization coordinates for GEMM tile decoding. -/
structure TileCoord where
  uM : ℝ
  uN : ℝ
  uK : ℝ
  uStages : ℝ

/-- Arbitrary discrete optimization coordinates for computable GEMM tile decoding. -/
structure DiscreteCoord where
  iM : ℕ
  iN : ℕ
  iK : ℕ
  iStages : ℕ
  deriving Repr, DecidableEq

/-- Shared-memory capacity expressed in scalar elements. -/
def elemCap (caps : HardwareCaps) : ℕ :=
  caps.smemCap / caps.elemBytes

/-- Dependent upper bound on `bm / 16` ensuring room for minimal `bn = 8`, `bk = 16`,
`stages = 1`. -/
def m_max (caps : HardwareCaps) : ℕ :=
  min 16 ((elemCap caps - 128) / 256)

/-- Dependent upper bound on `bn / 8` given `bm`, ensuring room for minimal `bk = 16`,
`stages = 1`. -/
def n_max (caps : HardwareCaps) (bm : ℕ) : ℕ :=
  min 32 ((elemCap caps - 16 * bm) / 128)

/-- Dependent upper bound on `bk / 16` given `(bm, bn)`, ensuring room for `stages = 1`. -/
def k_max (caps : HardwareCaps) (bm bn : ℕ) : ℕ :=
  min 8 (elemCap caps / (16 * (bm + bn)))

/-- Dependent upper bound on pipeline `stages` given `(bm, bn, bk)`. -/
def stagesMax (caps : HardwareCaps) (bm bn bk : ℕ) : ℕ :=
  min 8 (elemCap caps / (bm * bk + bk * bn))

/-- Generic 4-level ATF dependent chain-of-trees GEMM tile decoder parameterized by an
interval selector `sel`. -/
def decode_with {α : Type*} (sel : ℕ → ℕ → α → ℕ) (caps : HardwareCaps)
    (cM cN cK cS : α) : GemmTile :=
  let mBlocks := sel 1 (m_max caps) cM
  let bm := 16 * mBlocks
  let nBlocks := sel 1 (n_max caps bm) cN
  let bn := 8 * nBlocks
  let kBlocks := sel 1 (k_max caps bm bn) cK
  let bk := 16 * kBlocks
  let stages := sel 1 (stagesMax caps bm bn bk) cS
  ⟨bm, bn, bk, stages⟩

/-- Continuous-coordinate ATF dependent chain-of-trees GEMM tile decoder. -/
noncomputable def decode_tile (caps : HardwareCaps) (coord : TileCoord) : GemmTile :=
  decode_with chooseNat caps coord.uM coord.uN coord.uK coord.uStages

/-- Computable discrete-coordinate ATF dependent chain-of-trees GEMM tile decoder. -/
def decode_discrete (caps : HardwareCaps) (coord : DiscreteCoord) : GemmTile :=
  decode_with pickNat caps coord.iM coord.iN coord.iK coord.iStages

/-- Standard scalar widths (`1 ≤ elemBytes ≤ 8`, covering fp8/fp16/bf16/fp32/fp64) with
`smemCap ≥ 4096` satisfy the exact minimal aligned tile footprint `384 * elemBytes ≤ smemCap`. -/
theorem standard_fit (caps : HardwareCaps)
    (hSmem : 4096 ≤ caps.smemCap) (hElemPos : 0 < caps.elemBytes) (hElemMax : caps.elemBytes ≤ 8) :
    384 * caps.elemBytes ≤ caps.smemCap := by
  have _ := hElemPos
  omega

/-- Generic positivity of all four decoded GEMM parameters. -/
theorem decode_pos {α : Type*} (sel : ℕ → ℕ → α → ℕ)
    (hLo : ∀ lo hi x, lo ≤ sel lo hi x) (caps : HardwareCaps) (cM cN cK cS : α) :
    let t := decode_with sel caps cM cN cK cS
    0 < t.bm ∧ 0 < t.bn ∧ 0 < t.bk ∧ 1 ≤ t.stages := by
  dsimp only [decode_with]
  have hm := hLo 1 (m_max caps) cM
  have hn := hLo 1 (n_max caps (16 * sel 1 (m_max caps) cM)) cN
  have hk := hLo 1 (k_max caps (16 * sel 1 (m_max caps) cM)
    (8 * sel 1 (n_max caps (16 * sel 1 (m_max caps) cM)) cN)) cK
  have hs := hLo 1 (stagesMax caps (16 * sel 1 (m_max caps) cM)
    (8 * sel 1 (n_max caps (16 * sel 1 (m_max caps) cM)) cN)
    (16 * sel 1 (k_max caps (16 * sel 1 (m_max caps) cM)
      (8 * sel 1 (n_max caps (16 * sel 1 (m_max caps) cM)) cN)) cK)) cS
  omega

/-- Generic MMA alignment divisibility (`16 ∣ bm`, `8 ∣ bn`, `16 ∣ bk`). -/
theorem decode_align {α : Type*} (sel : ℕ → ℕ → α → ℕ)
    (caps : HardwareCaps) (cM cN cK cS : α) :
    let t := decode_with sel caps cM cN cK cS
    16 ∣ t.bm ∧ 8 ∣ t.bn ∧ 16 ∣ t.bk := by
  dsimp only [decode_with]
  exact ⟨dvd_mul_right 16 _, dvd_mul_right 8 _, dvd_mul_right 16 _⟩

/-- Generic exact SRAM budget soundness under the sharp minimal feasibility precondition
`0 < elemBytes` and `384 * elemBytes ≤ smemCap`. -/
theorem decode_sram {α : Type*} (sel : ℕ → ℕ → α → ℕ)
    (hLo : ∀ lo hi x, lo ≤ sel lo hi x)
    (hHi : ∀ lo hi x, lo ≤ hi → sel lo hi x ≤ hi)
    (caps : HardwareCaps) (hElem : 0 < caps.elemBytes)
    (hFit : 384 * caps.elemBytes ≤ caps.smemCap) (cM cN cK cS : α) :
    let t := decode_with sel caps cM cN cK cS
    t.stages * (t.bm * t.bk + t.bk * t.bn) * caps.elemBytes ≤ caps.smemCap := by
  dsimp only [decode_with]
  set C := elemCap caps
  have hC384 : 384 ≤ C := (Nat.le_div_iff_mul_le hElem).mpr hFit
  have hCBytes : C * caps.elemBytes ≤ caps.smemCap :=
    Nat.div_mul_le_self caps.smemCap caps.elemBytes
  -- Level 1: bm = 16 * mBlocks
  set mBlocks := sel 1 (m_max caps) cM
  set bm := 16 * mBlocks
  have hmMaxGe : 1 ≤ m_max caps := by
    unfold m_max
    change 1 ≤ min 16 ((C - 128) / 256)
    have h1 : 1 ≤ (C - 128) / 256 := (Nat.le_div_iff_mul_le (by decide : 0 < 256)).mpr (by omega)
    omega
  have hmLo : 1 ≤ mBlocks := hLo 1 (m_max caps) cM
  have hmHi : mBlocks ≤ (C - 128) / 256 :=
    le_trans (hHi 1 (m_max caps) cM hmMaxGe) (min_le_right _ _)
  have hbmBudget : 16 * bm + 128 ≤ C := by
    have h1 : mBlocks * 256 ≤ ((C - 128) / 256) * 256 := Nat.mul_le_mul_right 256 hmHi
    have h2 : ((C - 128) / 256) * 256 ≤ C - 128 := Nat.div_mul_le_self (C - 128) 256
    have h3 : 16 * bm = mBlocks * 256 := by dsimp only [bm]; ring
    omega
  -- Level 2: bn = 8 * nBlocks
  set nBlocks := sel 1 (n_max caps bm) cN
  set bn := 8 * nBlocks
  have hnMaxGe : 1 ≤ n_max caps bm := by
    unfold n_max
    change 1 ≤ min 32 ((C - 16 * bm) / 128)
    have h1 : 1 ≤ (C - 16 * bm) / 128 :=
      (Nat.le_div_iff_mul_le (by decide : 0 < 128)).mpr (by omega)
    omega
  have hnLo : 1 ≤ nBlocks := hLo 1 (n_max caps bm) cN
  have hnHi : nBlocks ≤ (C - 16 * bm) / 128 :=
    le_trans (hHi 1 (n_max caps bm) cN hnMaxGe) (min_le_right _ _)
  have hbnBudget : 16 * (bm + bn) ≤ C := by
    have h1 : nBlocks * 128 ≤ ((C - 16 * bm) / 128) * 128 := Nat.mul_le_mul_right 128 hnHi
    have h2 : ((C - 16 * bm) / 128) * 128 ≤ C - 16 * bm := Nat.div_mul_le_self (C - 16 * bm) 128
    have h3 : 16 * bn = nBlocks * 128 := by dsimp only [bn]; ring
    omega
  -- Level 3: bk = 16 * kBlocks
  set kBlocks := sel 1 (k_max caps bm bn) cK
  set bk := 16 * kBlocks
  have hmnPos : 0 < 16 * (bm + bn) := by
    have hbmPos : 16 ≤ bm := by dsimp only [bm]; omega
    omega
  have hkMaxGe : 1 ≤ k_max caps bm bn := by
    unfold k_max
    change 1 ≤ min 8 (C / (16 * (bm + bn)))
    have h1 : 1 ≤ C / (16 * (bm + bn)) := (Nat.le_div_iff_mul_le hmnPos).mpr (by omega)
    omega
  have hkLo : 1 ≤ kBlocks := hLo 1 (k_max caps bm bn) cK
  have hkHi : kBlocks ≤ C / (16 * (bm + bn)) :=
    le_trans (hHi 1 (k_max caps bm bn) cK hkMaxGe) (min_le_right _ _)
  have hTileElems : bm * bk + bk * bn ≤ C := by
    have h1 : kBlocks * (16 * (bm + bn)) ≤ (C / (16 * (bm + bn))) * (16 * (bm + bn)) :=
      Nat.mul_le_mul_right _ hkHi
    have h2 : (C / (16 * (bm + bn))) * (16 * (bm + bn)) ≤ C :=
      Nat.div_mul_le_self C (16 * (bm + bn))
    have h3 : bm * bk + bk * bn = kBlocks * (16 * (bm + bn)) := by dsimp only [bk]; ring
    omega
  -- Level 4: stages
  set stages := sel 1 (stagesMax caps bm bn bk) cS
  have hTilePos : 0 < bm * bk + bk * bn := by
    have hbmPos : 0 < bm := by dsimp only [bm]; omega
    have hbkPos : 0 < bk := by dsimp only [bk]; omega
    have hMul : 0 < bm * bk := Nat.mul_pos hbmPos hbkPos
    omega
  have hsMaxGe : 1 ≤ stagesMax caps bm bn bk := by
    unfold stagesMax
    change 1 ≤ min 8 (C / (bm * bk + bk * bn))
    have h1 : 1 ≤ C / (bm * bk + bk * bn) := (Nat.le_div_iff_mul_le hTilePos).mpr (by omega)
    omega
  have hsHi : stages ≤ C / (bm * bk + bk * bn) :=
    le_trans (hHi 1 (stagesMax caps bm bn bk) cS hsMaxGe) (min_le_right _ _)
  have hStageElems : stages * (bm * bk + bk * bn) ≤ C := by
    have h1 : stages * (bm * bk + bk * bn) ≤ (C / (bm * bk + bk * bn)) * (bm * bk + bk * bn) :=
      Nat.mul_le_mul_right _ hsHi
    have h2 : (C / (bm * bk + bk * bn)) * (bm * bk + bk * bn) ≤ C :=
      Nat.div_mul_le_self C (bm * bk + bk * bn)
    exact le_trans h1 h2
  exact le_trans (Nat.mul_le_mul_right caps.elemBytes hStageElems) hCBytes

/-- Positivity for `decode_tile`: `bm > 0 ∧ bn > 0 ∧ bk > 0 ∧ stages ≥ 1`. -/
theorem decode_gemm (caps : HardwareCaps) (coord : TileCoord) :
    let t := decode_tile caps coord
    t.bm > 0 ∧ t.bn > 0 ∧ t.bk > 0 ∧ t.stages ≥ 1 :=
  decode_pos chooseNat choose_ge caps coord.uM coord.uN coord.uK coord.uStages

/-- Alignment divisibility for `decode_tile`: `16 ∣ bm ∧ 8 ∣ bn ∧ 16 ∣ bk`. -/
theorem gemm_align (caps : HardwareCaps) (coord : TileCoord) :
    let t := decode_tile caps coord
    16 ∣ t.bm ∧ 8 ∣ t.bn ∧ 16 ∣ t.bk :=
  decode_align chooseNat caps coord.uM coord.uN coord.uK coord.uStages

/-- Every decoded tile has area divisible by `128` (hence by `warpSize = 32` or `64`). -/
theorem decode_dvd (caps : HardwareCaps) (coord : TileCoord) :
    128 ∣ (decode_tile caps coord).bm * (decode_tile caps coord).bn := by
  obtain ⟨⟨km, hm⟩, ⟨kn, hn⟩, _⟩ := gemm_align caps coord
  refine ⟨km * kn, ?_⟩
  rw [hm, hn]
  ring

/-- Exact shared-memory budget soundness for `decode_tile` under `384 * elemBytes ≤ smemCap`. -/
theorem gemm_sram (caps : HardwareCaps) (coord : TileCoord)
    (hElem : 0 < caps.elemBytes) (hFit : 384 * caps.elemBytes ≤ caps.smemCap) :
    let t := decode_tile caps coord
    t.stages * (t.bm * t.bk + t.bk * t.bn) * caps.elemBytes ≤ caps.smemCap :=
  decode_sram chooseNat choose_ge choose_le caps hElem hFit
    coord.uM coord.uN coord.uK coord.uStages

/-- Shared-memory budget soundness for `decode_tile` under standard scalar widths
(`smemCap ≥ 4096`, `0 < elemBytes ≤ 8`). -/
theorem decode_standard (caps : HardwareCaps) (coord : TileCoord)
    (hSmem : 4096 ≤ caps.smemCap) (hElemPos : 0 < caps.elemBytes) (hElemMax : caps.elemBytes ≤ 8) :
    let t := decode_tile caps coord
    t.stages * (t.bm * t.bk + t.bk * t.bn) * caps.elemBytes ≤ caps.smemCap :=
  gemm_sram caps coord hElemPos (standard_fit caps hSmem hElemPos hElemMax)

/-- Computable discrete decoder soundness: positivity, alignment, and exact SRAM budget. -/
theorem decode_sound (caps : HardwareCaps) (coord : DiscreteCoord)
    (hElem : 0 < caps.elemBytes) (hFit : 384 * caps.elemBytes ≤ caps.smemCap) :
    let t := decode_discrete caps coord
    (t.bm > 0 ∧ t.bn > 0 ∧ t.bk > 0 ∧ t.stages ≥ 1) ∧
    (16 ∣ t.bm ∧ 8 ∣ t.bn ∧ 16 ∣ t.bk) ∧
    t.stages * (t.bm * t.bk + t.bk * t.bn) * caps.elemBytes ≤ caps.smemCap :=
  ⟨decode_pos pickNat pick_ge caps coord.iM coord.iN coord.iK coord.iStages,
   decode_align pickNat caps coord.iM coord.iN coord.iK coord.iStages,
   decode_sram pickNat pick_ge pick_le caps hElem hFit
     coord.iM coord.iN coord.iK coord.iStages⟩

/-- Tile coverage completeness: ceiling-divided tiling by any positive `bm` covers `n`. -/
theorem tile_complete (n bm : ℕ) (hbm : 0 < bm) :
    ((n + bm - 1) / bm) * bm ≥ n := by
  have hmod : (n + bm - 1) % bm < bm := Nat.mod_lt (n + bm - 1) hbm
  have hdiv : bm * ((n + bm - 1) / bm) + (n + bm - 1) % bm = n + bm - 1 :=
    Nat.div_add_mod (n + bm - 1) bm
  have hcomm : ((n + bm - 1) / bm) * bm = bm * ((n + bm - 1) / bm) := Nat.mul_comm _ _
  omega

/-- Tile coverage completeness specialized to any decoded GEMM tile. -/
theorem decode_cover (caps : HardwareCaps) (coord : TileCoord) (n : ℕ) :
    let bm := (decode_tile caps coord).bm
    ((n + bm - 1) / bm) * bm ≥ n :=
  tile_complete n (decode_tile caps coord).bm (decode_gemm caps coord).1

/-- Clipped active extent of a tile starting at `start` within a problem of size `n`. -/
def tileSpan (bm n start : ℕ) : ℕ :=
  min bm (n - start)

/-- No `u32` wrap (`start + len < 2^32`) when `start < n < 2^32`. -/
theorem tile_wrap (bm n start : ℕ) (hStart : start < n) (hN : n < 2 ^ 32) :
    start + tileSpan bm n start < 2 ^ 32 := by
  unfold tileSpan
  omega

/-- Machine `BitVec 32` addition agrees with natural addition on every clipped tile span. -/
theorem tile_span (bm n start : ℕ) (hStart : start < n) (hN : n < 2 ^ 32) :
    (BitVec.ofNat 32 start + BitVec.ofNat 32 (tileSpan bm n start)).toNat =
      start + tileSpan bm n start := by
  have hBound := tile_wrap bm n start hStart hN
  have hStartBound : start < 2 ^ 32 := by omega
  have hLenBound : tileSpan bm n start < 2 ^ 32 := by omega
  simp only [BitVec.toNat_add, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hStartBound, Nat.mod_eq_of_lt hLenBound, Nat.mod_eq_of_lt hBound]

/-- Every local index inside a clipped tile avoids `u32` wrap via `Dispatch.machineAddress`. -/
theorem span_wrap (bm n start item : ℕ)
    (hStart : start < n) (hN : n < 2 ^ 32) (hItem : item < tileSpan bm n start) :
    (BitVec.ofNat 32 start + BitVec.ofNat 32 item).toNat = start + item := by
  have hAlloc : start + tileSpan bm n start ≤ n := by unfold tileSpan; omega
  exact Dispatch.machineAddress 32 start (tileSpan bm n start) n item hAlloc (le_of_lt hN) hItem

/-- Combined `u32` no-wrap and positivity guarantee for a decoded GEMM tile span. -/
theorem decode_wrap (caps : HardwareCaps) (coord : TileCoord)
    (n start : ℕ) (hStart : start < n) (hN : n < 2 ^ 32) :
    let len := tileSpan (decode_tile caps coord).bm n start
    0 < len ∧ len ≤ (decode_tile caps coord).bm ∧ start + len ≤ n ∧ start + len < 2 ^ 32 := by
  have hbm := (decode_gemm caps coord).1
  dsimp only [tileSpan]
  omega

/-- Unified GEMM tile decoder soundness combining positivity, MMA alignment divisibility,
exact SRAM budget, ceiling-tile coverage completeness, and `u32` no-wrap tile spans. -/
theorem gemm_sound (caps : HardwareCaps) (coord : TileCoord)
    (hElem : 0 < caps.elemBytes) (hFit : 384 * caps.elemBytes ≤ caps.smemCap) :
    let t := decode_tile caps coord
    (t.bm > 0 ∧ t.bn > 0 ∧ t.bk > 0 ∧ t.stages ≥ 1) ∧
    (16 ∣ t.bm ∧ 8 ∣ t.bn ∧ 16 ∣ t.bk) ∧
    t.stages * (t.bm * t.bk + t.bk * t.bn) * caps.elemBytes ≤ caps.smemCap ∧
    (∀ n : ℕ, ((n + t.bm - 1) / t.bm) * t.bm ≥ n) ∧
    (∀ n start : ℕ, start < n → n < 2 ^ 32 → start + tileSpan t.bm n start < 2 ^ 32) :=
  ⟨decode_gemm caps coord,
   gemm_align caps coord,
   gemm_sram caps coord hElem hFit,
   fun n ↦ decode_cover caps coord n,
   fun n start hStart hN ↦ tile_wrap (decode_tile caps coord).bm n start hStart hN⟩

end GemmTileDecoder

section BpannDecoder

/-- Decoded neighbor/BPANN index, search-band, and pending-flush thresholds. -/
structure BpannThresholds where
  indexMax : ℕ
  exhaustiveLimit : ℕ
  skipLimit : ℕ
  softThreshold : ℕ
  hardThreshold : ℕ
  deriving Repr, DecidableEq

/-- Continuous fractional coordinates for dependent BPANN threshold decoding. -/
structure BpannCoord where
  uIndexMax : ℝ
  uExhaustive : ℝ
  uSkip : ℝ
  uSoft : ℝ
  uHard : ℝ

/-- ATF-style dependent threshold decoder conditioned on workload size `(n, d)`. -/
noncomputable def decodeBpann (n d : ℕ) (coord : BpannCoord) : BpannThresholds :=
  let indexMax := chooseNat 3 (max 32 (min 256 (3 + n / 32 + d))) coord.uIndexMax
  let exhaustiveLimit := chooseNat 1 (max 2500 n) coord.uExhaustive
  let skipLimit := chooseNat exhaustiveLimit (max exhaustiveLimit (max 150000 (2 * n))) coord.uSkip
  let softThreshold := chooseNat 1 (max 1000 (n / 4)) coord.uSoft
  let hardThreshold :=
    chooseNat softThreshold (max softThreshold (max 3000 (4 * softThreshold + n))) coord.uHard
  ⟨indexMax, exhaustiveLimit, skipLimit, softThreshold, hardThreshold⟩

/-- Every decoded BPANN threshold bundle satisfies `BpannTuning::validate` invariants:
`3 ≤ indexMax`, `0 < exhaustiveLimit ≤ skipLimit`, and `0 < softThreshold ≤ hardThreshold`. -/
theorem decode_bpann (n d : ℕ) (coord : BpannCoord) :
    let cfg := decodeBpann n d coord
    3 ≤ cfg.indexMax ∧
    0 < cfg.exhaustiveLimit ∧ cfg.exhaustiveLimit ≤ cfg.skipLimit ∧
    0 < cfg.softThreshold ∧ cfg.softThreshold ≤ cfg.hardThreshold := by
  dsimp only [decodeBpann]
  have hIdx : 3 ≤ chooseNat 3 (max 32 (min 256 (3 + n / 32 + d))) coord.uIndexMax :=
    choose_ge _ _ _
  have hEx : 1 ≤ chooseNat 1 (max 2500 n) coord.uExhaustive :=
    choose_ge _ _ _
  have hSkip : chooseNat 1 (max 2500 n) coord.uExhaustive ≤
      chooseNat (chooseNat 1 (max 2500 n) coord.uExhaustive)
        (max (chooseNat 1 (max 2500 n) coord.uExhaustive) (max 150000 (2 * n))) coord.uSkip :=
    choose_ge _ _ _
  have hSoft : 1 ≤ chooseNat 1 (max 1000 (n / 4)) coord.uSoft :=
    choose_ge _ _ _
  have hHard : chooseNat 1 (max 1000 (n / 4)) coord.uSoft ≤
      chooseNat (chooseNat 1 (max 1000 (n / 4)) coord.uSoft)
        (max (chooseNat 1 (max 1000 (n / 4)) coord.uSoft)
          (max 3000 (4 * chooseNat 1 (max 1000 (n / 4)) coord.uSoft + n))) coord.uHard :=
    choose_ge _ _ _
  omega

/-- Skip-edge build predicate matching `BpannTuning::rows_edges`. -/
def BpannThresholds.rowsEdges (cfg : BpannThresholds) (rows : ℕ) : Prop :=
  cfg.exhaustiveLimit < rows ∧ rows ≤ cfg.skipLimit

/-- Skip-refinement search predicate matching `BpannTuning::refine_search`. -/
def BpannThresholds.refineSearch (cfg : BpannThresholds) (rows : ℕ) : Prop :=
  ¬ (rows ≤ cfg.exhaustiveLimit) ∧ rows ≤ cfg.skipLimit

/-- Skip-edge construction and skip-refinement search agree identically on all row counts. -/
theorem decode_equiv (n d rows : ℕ) (coord : BpannCoord) :
    (decodeBpann n d coord).rowsEdges rows ↔ (decodeBpann n d coord).refineSearch rows := by
  unfold BpannThresholds.rowsEdges BpannThresholds.refineSearch
  omega

end BpannDecoder

section OnlineCommit

/-- Measured latency profile (`p50` median, `tail` latency spread/quantile, weight `tailWeight`). -/
structure LatencyProfile (Config : Type*) where
  p50 : Config → ℝ
  tail : Config → ℝ
  tailWeight : ℝ

/-- Scalarized latency objective `p50(s) + tailWeight * tail(s)`. -/
def latencyOf {Config : Type*} (lat : LatencyProfile Config) (s : Config) : ℝ :=
  lat.p50 s + lat.tailWeight * lat.tail s

/-- Non-negativity of `latencyOf` when `p50`, `tail`, and `tailWeight` are non-negative. -/
theorem latency_nonneg {Config : Type*} (lat : LatencyProfile Config) (s : Config)
    (hW : 0 ≤ lat.tailWeight) (hP50 : 0 ≤ lat.p50 s) (hTail : 0 ≤ lat.tail s) :
    0 ≤ latencyOf lat s := by
  unfold latencyOf
  nlinarith

/-- Componentwise monotonicity of `latencyOf` under `tailWeight ≥ 0`. -/
theorem latency_mono {Config : Type*} (lat : LatencyProfile Config) (s₁ s₂ : Config)
    (hW : 0 ≤ lat.tailWeight) (hP50 : lat.p50 s₁ ≤ lat.p50 s₂)
    (hTail : lat.tail s₁ ≤ lat.tail s₂) :
    latencyOf lat s₁ ≤ latencyOf lat s₂ := by
  unfold latencyOf
  nlinarith

/-- Guarded online autotune commit reusing `BauxResearch.Optimization.EnnCommit.objectiveCommit`. -/
noncomputable def autotuneCommit {Config : Type*} (lat : LatencyProfile Config)
    (inc cand : Config) (margin : ℝ) : Config :=
  EnnCommit.objectiveCommit (latencyOf lat) inc cand margin

/-- Monotonicity: under `margin ≥ 0`, guarded commit never regresses scalarized latency. -/
theorem autotune_le {Config : Type*} (lat : LatencyProfile Config)
    (inc cand : Config) (margin : ℝ) (hMargin : 0 ≤ margin) :
    latencyOf lat (autotuneCommit lat inc cand margin) ≤ latencyOf lat inc :=
  EnnCommit.commit_le (latencyOf lat) inc cand margin hMargin

/-- Stability / noise rejection: improvements within `margin` retain the incumbent verbatim. -/
theorem autotune_stable {Config : Type*} (lat : LatencyProfile Config)
    (inc cand : Config) (margin : ℝ)
    (hNoise : latencyOf lat inc - latencyOf lat cand ≤ margin) :
    autotuneCommit lat inc cand margin = inc := by
  unfold autotuneCommit EnnCommit.objectiveCommit EnnCommit.scalarCommit EnnCommit.accepts
  split_ifs with h
  · linarith
  · rfl

/-- Direct acceptance criterion: strictly clearing `margin` promotes the candidate. -/
theorem autotune_accept {Config : Type*} (lat : LatencyProfile Config)
    (inc cand : Config) (margin : ℝ)
    (hGain : margin < latencyOf lat inc - latencyOf lat cand) :
    autotuneCommit lat inc cand margin = cand := by
  unfold autotuneCommit EnnCommit.objectiveCommit EnnCommit.scalarCommit EnnCommit.accepts
  split_ifs with h
  · rfl
  · linarith

/-- Strict progress on accepted promotion: any distinct promoted candidate strictly improves
latency by more than `margin`. -/
theorem autotune_progress {Config : Type*} (lat : LatencyProfile Config)
    (inc cand : Config) (margin : ℝ)
    (hPromoted : autotuneCommit lat inc cand margin = cand) (hNe : cand ≠ inc) :
    latencyOf lat cand < latencyOf lat inc - margin := by
  unfold autotuneCommit EnnCommit.objectiveCommit EnnCommit.scalarCommit EnnCommit.accepts
    at hPromoted
  split_ifs at hPromoted with h
  · linarith
  · exact absurd hPromoted.symm hNe

/-- Sequential online autotune session over a list of `(candidate, margin)` trials. -/
noncomputable def autotuneSequence {Config : Type*} (lat : LatencyProfile Config)
    (inc : Config) (trials : List (Config × ℝ)) : Config :=
  trials.foldl (fun cur trial ↦ autotuneCommit lat cur trial.1 trial.2) inc

/-- Any finite sequence of guarded trials with non-negative margins never regresses latency
above the initial incumbent. -/
theorem autotune_sequence {Config : Type*} (lat : LatencyProfile Config)
    (inc : Config) (trials : List (Config × ℝ))
    (hMargins : ∀ trial ∈ trials, 0 ≤ trial.2) :
    latencyOf lat (autotuneSequence lat inc trials) ≤ latencyOf lat inc := by
  induction trials generalizing inc with
  | nil => exact le_refl _
  | cons head tail ih =>
    have hHead : 0 ≤ head.2 := hMargins head (List.mem_cons_self ..)
    have hTail : ∀ t ∈ tail, 0 ≤ t.2 := fun t ht ↦ hMargins t (List.mem_cons_of_mem head ht)
    have hStep := autotune_le lat inc head.1 head.2 hHead
    have hRest := ih (autotuneCommit lat inc head.1 head.2) hTail
    exact le_trans hRest hStep

end OnlineCommit

section ContextBucket

/-- Log-scale `(N, D)` workload context bucket `(⌊log₂ N⌋, ⌊log₂ D⌋)`. -/
structure ContextBucket where
  nBucket : ℕ
  dBucket : ℕ
  deriving Repr, DecidableEq

/-- Map workload dimensions `(n, d)` into their log-scale context bucket. -/
def contextBucket (n d : ℕ) : ContextBucket :=
  ⟨Nat.log2 n, Nat.log2 d⟩

/-- `Nat.log2` bucketing is monotone. -/
theorem log_mono {n₁ n₂ : ℕ} (h : n₁ ≤ n₂) : Nat.log2 n₁ ≤ Nat.log2 n₂ := by
  by_cases h1 : n₁ = 0
  · subst h1
    exact Nat.zero_le _
  · have h2 : n₂ ≠ 0 := by omega
    exact (Nat.le_log2 h2).mpr (le_trans (Nat.log2_self_le h1) h)

/-- Log-scale `(N, D)` context bucketing is monotone in both workload dimensions. -/
theorem context_mono {n₁ n₂ d₁ d₂ : ℕ} (hn : n₁ ≤ n₂) (hd : d₁ ≤ d₂) :
    (contextBucket n₁ d₁).nBucket ≤ (contextBucket n₂ d₂).nBucket ∧
    (contextBucket n₁ d₁).dBucket ≤ (contextBucket n₂ d₂).dBucket :=
  ⟨log_mono hn, log_mono hd⟩

/-- Every positive dimension `n` lies inside its exact dyadic octave `[2^b, 2^(b+1))`. -/
theorem log_octave {n : ℕ} (hn : 0 < n) :
    2 ^ Nat.log2 n ≤ n ∧ n < 2 ^ (Nat.log2 n + 1) :=
  ⟨Nat.log2_self_le (Nat.ne_of_gt hn), Nat.lt_log2_self⟩

end ContextBucket

section StreamedContext

/-- Every chunk-local token index `(c, t)` stays strictly within the streamed
sequence length `numChunks * chunkRows`. -/
theorem streamed_lt {numChunks chunkRows c t : ℕ}
    (hc : c < numChunks) (ht : t < chunkRows) :
    c * chunkRows + t < numChunks * chunkRows := by
  have h1 : (c + 1) * chunkRows ≤ numChunks * chunkRows :=
    Nat.mul_le_mul_right chunkRows hc
  have h2 : c * chunkRows + t < (c + 1) * chunkRows := by
    rw [Nat.add_mul, Nat.one_mul]
    omega
  exact lt_of_lt_of_le h2 h1

/-- Exact `u32` non-wrap bound for `T ≤ 1_048_576` (`1M`) streamed `[T, 128]`
compact KV addressing (`cast_kv16`, `boep_em_q`, `boep_em_kv_part`). -/
theorem streamed_wrap {total pos col : ℕ}
    (hTotal : total ≤ 1_048_576) (hPos : pos < total) (hCol : col < 128) :
    pos * 128 + col < 2 ^ 32 := by
  omega

/-- Exact `T = 1,048,576` (`1M`) streamed chunk decomposition and octave keys. -/
theorem streamed_m :
    256 * 4096 = 1_048_576 ∧ Nat.log2 1_048_576 = 20 ∧ Nat.log2 4096 = 12 := by
  decide

/-- Chunked accumulation over `numChunks` contiguous `chunkRows`-token chunks
equals the exact full-sequence sum over `numChunks * chunkRows`. -/
theorem streamed_exact (f : ℕ → ℝ) (numChunks chunkRows : ℕ) :
    (∑ c ∈ Finset.range numChunks, ∑ t ∈ Finset.range chunkRows, f (c * chunkRows + t)) =
      ∑ i ∈ Finset.range (numChunks * chunkRows), f i := by
  induction numChunks with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ih, Nat.succ_mul, Finset.sum_range_add]

end StreamedContext

section RooflineModel

/-- Active threadblocks/threadgroups per compute unit bounded by thread, register, shared-memory,
and hardware-slot capacities, matching `baux::semantics::autotune::roofline::occ_blocks`. -/
def occBlocks (regs smem threads maxThreads regsPerCu smemCap maxTg : ℕ) : ℕ :=
  if threads = 0 ∨ maxThreads < threads ∨ maxTg = 0 then 0
  else
    let byThreads := maxThreads / threads
    let byRegs := if regs = 0 then maxTg else regsPerCu / (regs * threads)
    let bySmem := if smem = 0 then maxTg else smemCap / smem
    min maxTg (min byThreads (min byRegs bySmem))

/-- Active occupancy never exceeds the per-CU hardware threadgroup limit. -/
theorem occ_tg (regs smem threads maxThreads regsPerCu smemCap maxTg : ℕ) :
    occBlocks regs smem threads maxThreads regsPerCu smemCap maxTg ≤ maxTg := by
  unfold occBlocks
  by_cases hBad : threads = 0 ∨ maxThreads < threads ∨ maxTg = 0
  · simp [hBad]
  · simp only [hBad, ↓reduceIte]
    exact min_le_left _ _

/-- Active occupancy never exceeds the compute unit's shared-memory / threadgroup-memory budget. -/
theorem occ_sound (regs smem threads maxThreads regsPerCu smemCap maxTg : ℕ)
    (hSmem : 0 < smem) :
    occBlocks regs smem threads maxThreads regsPerCu smemCap maxTg * smem ≤ smemCap := by
  unfold occBlocks
  by_cases hBad : threads = 0 ∨ maxThreads < threads ∨ maxTg = 0
  · simp [hBad]
  · have hne : smem ≠ 0 := Nat.ne_of_gt hSmem
    simp only [hBad, hne, ↓reduceIte]
    have hLe :
        min maxTg (min (maxThreads / threads)
          (min (if regs = 0 then maxTg else regsPerCu / (regs * threads)) (smemCap / smem))) ≤
          smemCap / smem :=
      le_trans (min_le_right _ _) (le_trans (min_le_right _ _) (min_le_right _ _))
    exact le_trans (Nat.mul_le_mul_right smem hLe) (Nat.div_mul_le_self smemCap smem)

/-- Active occupancy never exceeds the compute unit's register file capacity. -/
theorem occ_blocks (regs smem threads maxThreads regsPerCu smemCap maxTg : ℕ)
    (hRegs : 0 < regs) :
    occBlocks regs smem threads maxThreads regsPerCu smemCap maxTg * (regs * threads) ≤ regsPerCu := by
  unfold occBlocks
  by_cases hBad : threads = 0 ∨ maxThreads < threads ∨ maxTg = 0
  · simp [hBad]
  · have hne : regs ≠ 0 := Nat.ne_of_gt hRegs
    simp only [hBad, hne, ↓reduceIte]
    have hLe :
        min maxTg (min (maxThreads / threads)
          (min (regsPerCu / (regs * threads)) (if smem = 0 then maxTg else smemCap / smem))) ≤
          regsPerCu / (regs * threads) :=
      le_trans (min_le_right _ _) (le_trans (min_le_right _ _) (min_le_left _ _))
    exact le_trans (Nat.mul_le_mul_right (regs * threads) hLe)
      (Nat.div_mul_le_self regsPerCu (regs * threads))

/-- Ceiling wave count `⌈ctas / slots⌉`, matching `baux::semantics::autotune::roofline::wave_count`. -/
def waveCount (ctas slots : ℕ) : ℕ :=
  if ctas = 0 ∨ slots = 0 then 0 else (ctas + slots - 1) / slots

/-- `waveCount` waves of `slots` concurrent threadblocks cover all `ctas`. -/
theorem wave_cover {ctas slots : ℕ} (hSlots : 0 < slots) :
    ctas ≤ waveCount ctas slots * slots := by
  unfold waveCount
  split_ifs with h
  · rcases h with rfl | h0
    · simp
    · omega
  · have hPos : 0 < ctas := by omega
    have hMod := Nat.div_add_mod (ctas + slots - 1) slots
    have hLt := Nat.mod_lt (ctas + slots - 1) hSlots
    rw [Nat.mul_comm]
    omega

/-- `waveCount` is minimal: one fewer wave leaves at least one CTA unscheduled. -/
theorem wave_minimal {ctas slots : ℕ} (hCtas : 0 < ctas) (hSlots : 0 < slots) :
    (waveCount ctas slots - 1) * slots < ctas := by
  unfold waveCount
  have hNot : ¬(ctas = 0 ∨ slots = 0) := by omega
  simp only [hNot, ↓reduceIte]
  have hGe : 1 ≤ (ctas + slots - 1) / slots := by
    exact (Nat.le_div_iff_mul_le hSlots).mpr (by omega)
  have hMul : ((ctas + slots - 1) / slots) * slots ≤ ctas + slots - 1 := by
    exact Nat.div_mul_le_self (ctas + slots - 1) slots
  rw [Nat.sub_mul, Nat.one_mul]
  omega

/-- Tail-wave quantization overhead `⌈ctas / slots⌉ * slots / ctas`. -/
noncomputable def waveFactor (ctas slots : ℕ) : ℝ :=
  ((waveCount ctas slots * slots : ℕ) : ℝ) / (ctas : ℝ)

/-- Wave quantization overhead is always at least `1` for any feasible launch. -/
theorem wave_one {ctas slots : ℕ} (hCtas : 0 < ctas) (hSlots : 0 < slots) :
    1 ≤ waveFactor ctas slots := by
  unfold waveFactor
  have hCtasR : (0 : ℝ) < (ctas : ℝ) := by exact_mod_cast hCtas
  rw [one_le_div hCtasR]
  exact_mod_cast wave_cover hSlots

/-- Perfect wave alignment (`slots ∣ ctas`) achieves zero wave-quantization loss (`waveFactor = 1`). -/
theorem wave_dvd {ctas slots : ℕ} (hCtas : 0 < ctas) (hSlots : 0 < slots)
    (hDvd : slots ∣ ctas) :
    waveFactor ctas slots = 1 := by
  unfold waveFactor waveCount
  have hNot : ¬(ctas = 0 ∨ slots = 0) := by omega
  simp only [hNot, ↓reduceIte]
  rcases hDvd with ⟨q, rfl⟩
  have hq : 0 < q := by nlinarith
  have hDiv : (slots * q + slots - 1) / slots = q := by
    have hEq : slots * q + slots - 1 = (slots - 1) + slots * q := by omega
    rw [hEq, Nat.add_mul_div_left _ _ hSlots, Nat.div_eq_of_lt (by omega)]
    omega
  rw [hDiv]
  have hNe : ((slots * q : ℕ) : ℝ) ≠ 0 := by exact_mod_cast Nat.ne_of_gt hCtas
  have hComm : ((q * slots : ℕ) : ℝ) = ((slots * q : ℕ) : ℝ) := by
    exact_mod_cast Nat.mul_comm q slots
  rw [hComm, div_self hNe]

/-- Analytical roofline floor `max(flops / peak, bytes / bw)`. -/
noncomputable def rooflineNs (flops bytes peak bw : ℝ) : ℝ :=
  max (flops / peak) (bytes / bw)

/-- Roofline floor dominates both compute and bandwidth bounds and is positive for positive FLOPs. -/
theorem roofline_bounds {flops bytes peak bw : ℝ} (hFlops : 0 < flops) (hPeak : 0 < peak) :
    flops / peak ≤ rooflineNs flops bytes peak bw ∧
    bytes / bw ≤ rooflineNs flops bytes peak bw ∧
    0 < rooflineNs flops bytes peak bw := by
  unfold rooflineNs
  refine ⟨le_max_left _ _, le_max_right _ _, lt_of_lt_of_le (div_pos hFlops hPeak) (le_max_left _ _)⟩

/-- Achieved hardware efficiency `rooflineNs / measured` is at most `1` whenever measured latency
respects the physical roofline. -/
theorem roofline_one {flops bytes peak bw meas : ℝ} (hMeas : 0 < meas)
    (hPhys : rooflineNs flops bytes peak bw ≤ meas) :
    rooflineNs flops bytes peak bw / meas ≤ 1 :=
  (div_le_one hMeas).mpr hPhys

end RooflineModel

section DecoupledBo

open scoped BigOperators

/-- Kernel-weighted Laplace probability of feasibility (`arXiv:2212.11142`):
`(1 + num) / (2 + den)` where `num = ∑ w_i c_i` and `den = ∑ w_i`. -/
noncomputable def pofVal (num den : ℝ) : ℝ :=
  (1 + num) / (2 + den)

/-- Empty-history Laplace feasibility prior equals `1 / 2`. -/
theorem pof_prior : pofVal 0 0 = 1 / 2 := by
  unfold pofVal
  norm_num

/-- Laplace probability of feasibility stays strictly inside `(0, 1)` for any nonnegative
weighted sum `0 ≤ num ≤ den`. -/
theorem pof_bounds {num den : ℝ} (hNum : 0 ≤ num) (hLe : num ≤ den) :
    0 < pofVal num den ∧ pofVal num den < 1 := by
  unfold pofVal
  have hDen : 0 < 2 + den := by linarith
  exact ⟨div_pos (by linarith) hDen, (div_lt_one hDen).mpr (by linarith)⟩

/-- Observing a feasible schedule (`c = 1`, `w > 0`) strictly increases Laplace feasibility. -/
theorem pof_feas {num den w : ℝ} (hNum : 0 ≤ num) (hLe : num ≤ den) (hw : 0 < w) :
    pofVal num den < pofVal (num + w) (den + w) := by
  unfold pofVal
  have hd1 : 0 < 2 + den := by linarith
  have hd2 : 0 < 2 + (den + w) := by linarith
  rw [div_lt_div_iff₀ hd1 hd2]
  nlinarith

/-- Observing an infeasible schedule (`c = 0`, `w > 0`) strictly decreases Laplace feasibility. -/
theorem pof_infeas {num den w : ℝ} (hNum : 0 ≤ num) (hLe : num ≤ den) (hw : 0 < w) :
    pofVal num (den + w) < pofVal num den := by
  unfold pofVal
  have hd1 : 0 < 2 + (den + w) := by linarith
  have hd2 : 0 < 2 + den := by linarith
  rw [div_lt_div_iff₀ hd1 hd2]
  nlinarith

/-- Finite-history kernel-weighted Laplace feasibility probability over index set `s`. -/
noncomputable def pofSum {ι : Type*} (s : Finset ι) (w c : ι → ℝ) : ℝ :=
  pofVal (∑ i ∈ s, w i * c i) (∑ i ∈ s, w i)

/-- Every finite history with nonnegative weights `w` and labels `c ∈ [0, 1]` yields a strict
interior feasibility probability in `(0, 1)`. -/
theorem pof_sum {ι : Type*} (s : Finset ι) (w c : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hc0 : ∀ i ∈ s, 0 ≤ c i) (hc1 : ∀ i ∈ s, c i ≤ 1) :
    0 < pofSum s w c ∧ pofSum s w c < 1 := by
  unfold pofSum
  have hNum : 0 ≤ ∑ i ∈ s, w i * c i :=
    Finset.sum_nonneg (fun i hi ↦ mul_nonneg (hw i hi) (hc0 i hi))
  have hLe : ∑ i ∈ s, w i * c i ≤ ∑ i ∈ s, w i :=
    Finset.sum_le_sum (fun i hi ↦ by nlinarith [hw i hi, hc1 i hi])
  exact pof_bounds hNum hLe

/-- Delta-BO residual target `δ(s) = y(s) - m(s)` (`arXiv:2511.03125`). -/
def deltaRes (y m : ℝ) : ℝ :=
  y - m

/-- Exact zero-bias recovery `m + δ = y` for any misspecified analytical roofline baseline `m`. -/
theorem delta_recov (y m : ℝ) : m + deltaRes y m = y := by
  unfold deltaRes
  ring

/-- Pairwise log-latency differences reconstructed from delta residuals are invariant to any
additive log-thermal drift `shift` and any per-schedule baseline `ma`, `mb`. -/
theorem delta_shift (ya yb ma mb shift : ℝ) :
    (ma + deltaRes (ya + shift) ma) - (mb + deltaRes (yb + shift) mb) = ya - yb := by
  unfold deltaRes
  ring

/-- Decaying piBO analytical roofline belief `exp(-beta * excess / step)` (`arXiv:2204.11051`). -/
noncomputable def piboWeight (excess beta step : ℝ) : ℝ :=
  Real.exp (-beta * excess / step)

/-- Analytical roofline optimum (`excess = 0`) receives unit piBO weight `1`. -/
theorem pibo_opt (beta step : ℝ) : piboWeight 0 beta step = 1 := by
  unfold piboWeight
  simp

/-- piBO decaying belief lies in `(0, 1]` for nonnegative excess cost, `beta ≥ 0`, `step > 0`. -/
theorem pibo_bounds {excess beta step : ℝ} (he : 0 ≤ excess) (hb : 0 ≤ beta) (hs : 0 < step) :
    0 < piboWeight excess beta step ∧ piboWeight excess beta step ≤ 1 := by
  unfold piboWeight
  refine ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr ?_⟩
  exact div_nonpos_of_nonpos_of_nonneg (by nlinarith) (le_of_lt hs)

/-- piBO belief monotonically decays toward `1` as evaluation step increases (`0 < t1 ≤ t2`). -/
theorem pibo_decay {excess beta t1 t2 : ℝ} (he : 0 ≤ excess) (hb : 0 ≤ beta)
    (ht1 : 0 < t1) (h12 : t1 ≤ t2) :
    piboWeight excess beta t1 ≤ piboWeight excess beta t2 := by
  unfold piboWeight
  apply Real.exp_le_exp.mpr
  have ht2 : 0 < t2 := lt_of_lt_of_le ht1 h12
  have hProd : 0 ≤ beta * excess := mul_nonneg hb he
  rw [div_le_div_iff₀ ht1 ht2]
  nlinarith [hProd, h12]

end DecoupledBo

#print axioms choose_surj
#print axioms decode_gemm
#print axioms gemm_align
#print axioms decode_dvd
#print axioms gemm_sram
#print axioms decode_standard
#print axioms decode_sound
#print axioms decode_cover
#print axioms tile_wrap
#print axioms tile_span
#print axioms span_wrap
#print axioms decode_wrap
#print axioms gemm_sound
#print axioms decode_bpann
#print axioms decode_equiv
#print axioms autotune_le
#print axioms autotune_stable
#print axioms autotune_accept
#print axioms autotune_progress
#print axioms autotune_sequence
#print axioms log_mono
#print axioms context_mono
#print axioms log_octave
#print axioms streamed_lt
#print axioms streamed_wrap
#print axioms streamed_m
#print axioms streamed_exact
#print axioms occ_tg
#print axioms occ_sound
#print axioms occ_blocks
#print axioms wave_cover
#print axioms wave_minimal
#print axioms wave_one
#print axioms wave_dvd
#print axioms roofline_bounds
#print axioms roofline_one
#print axioms pof_prior
#print axioms pof_bounds
#print axioms pof_feas
#print axioms pof_infeas
#print axioms pof_sum
#print axioms delta_recov
#print axioms delta_shift
#print axioms pibo_opt
#print axioms pibo_bounds
#print axioms pibo_decay

end BauxResearch.Semantics.Autotune
