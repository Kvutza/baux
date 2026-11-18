//! Algebraic multi-level tiling, fragmented register layouts, memory spaces,
//! and lifetime-aliased shared-memory union arenas (`#![no_std]`).
//!
//! Models the layout algebra used across Apple Metal 4 `cooperative_tensor`
//! and NVIDIA Hopper/Blackwell `wgmma`/`tcgen05` pipelines:
//! - [`Tiling`]: nested suffix-unfolding permutations with exact shape, stride,
//!   index, and canonicalization rules.
//! - [`TiledLayout`]: partitions a tiled suffix across warps/simdgroups, lanes,
//!   vector registers, [`DimPart::Replicated`], and lazy
//!   [`DimPart::Unreduced`].
//! - [`SharedTransform`]: shared-memory tiling and swizzle
//!   (`32B`/`64B`/`128B`).
//! - [`SharedNode`] / [`SharedPlan`]: static `Union` lifetime overlay with
//!   alignment checks (including 8-byte `mbarrier` alignment) and hardware
//!   capacity verification.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Hardware memory hierarchy modeled by the tile intermediate representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemorySpace {
    /// High-bandwidth / unified device memory (`device` on Metal, `gmem` on
    /// CUDA).
    Global,
    /// On-chip scratchpad (`threadgroup` on Metal, `smem` on CUDA).
    Shared,
    /// Thread-private fragmented register tile (`cooperative_tensor` /
    /// `FragmentedArray`).
    Reg,
    /// Dedicated tensor-core accumulator memory (`tmem` on Blackwell `sm_100`).
    Tensor,
    /// Symmetric multi-GPU peer memory (`remote_ref` / NVSHMEM / Multimem).
    Remote,
}

/// Pallas/Mosaic serpentine `planar_snake` L2-friendly 2D tile traversal.
///
/// Maps linear tile index `lin` in `0..(m_iters * n_iters)` to `(m_idx, n_idx)`
/// snaking back and forth across panels of width `width` so adjacent tiles
/// share an L2-resident edge instead of jumping across rows/columns.
pub const fn planar_snake(
    lin: u32,
    m_iters: u32,
    n_iters: u32,
    minor_m: bool,
    width: u32,
) -> (u32, u32) {
    if m_iters == 0 || n_iters == 0 {
        return (0, 0);
    }
    let (major_n, minor_n) = if minor_m {
        (n_iters, m_iters)
    } else {
        (m_iters, n_iters)
    };
    let w = if width == 0 {
        1
    } else if width > major_n {
        major_n
    } else {
        width
    };
    let panel = w * minor_n;
    let pid = lin / panel;
    let rem = lin - pid * panel;
    let base = pid * w;
    let pw = if base + w <= major_n {
        w
    } else {
        major_n - base
    };
    let minor_raw = rem / pw;
    let major_off = rem - minor_raw * pw;
    let minor_idx = if (pid & 1) == 1 {
        minor_n - 1 - minor_raw
    } else {
        minor_raw
    };
    let major_idx = base + major_off;
    if minor_m {
        (minor_idx, major_idx)
    } else {
        (major_idx, minor_idx)
    }
}

/// Pallas-style windowed tile specification (`BlockSpec`) supporting pullback
/// fusion and static `PROMISE_IN_BOUNDS` verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    pub block_shape: Vec<u32>,
    /// Axis mapping from logical grid axes to block axes (`None` = invariant).
    pub grid_map: Vec<Option<usize>>,
    pub space: MemorySpace,
}

impl BlockSpec {
    pub fn new(block_shape: Vec<u32>, grid_map: Vec<Option<usize>>, space: MemorySpace) -> Self {
        Self {
            block_shape,
            grid_map,
            space,
        }
    }

    /// True if all windowed accesses over `full_shape` stay statically in
    /// bounds (`dim % block == 0`), unlocking `OOBFillMode::PROMISE_IN_BOUNDS`
    /// / static Metal 4 tensor slices.
    pub fn in_bounds(&self, full_shape: &[u32]) -> bool {
        if self.block_shape.len() != full_shape.len() {
            return false;
        }
        self.block_shape
            .iter()
            .zip(full_shape)
            .all(|(&b, &d)| b > 0 && d % b == 0)
    }

    /// True if this operand does not depend on loop axis `loop_axis` (hoist
    /// outside the pipeline loop, e.g., `Q` in attention).
    pub fn is_invariant(&self, loop_axis: usize) -> bool {
        !self.grid_map.contains(&Some(loop_axis))
    }

    /// Pull a `BlockSpec` backward through a transpose permutation `perm`.
    pub fn pull_transpose(&self, perm: &[usize]) -> Result<Self, String> {
        if perm.len() != self.block_shape.len() || perm.len() != self.grid_map.len() {
            return Err(format!(
                "transpose perm rank {} != block rank {}",
                perm.len(),
                self.block_shape.len()
            ));
        }
        let mut bs = vec![0u32; perm.len()];
        let mut gm = vec![None; perm.len()];
        for (out_ax, &in_ax) in perm.iter().enumerate() {
            if in_ax >= perm.len() {
                return Err(format!("invalid perm axis {in_ax}"));
            }
            bs[in_ax] = self.block_shape[out_ax];
            gm[in_ax] = self.grid_map[out_ax];
        }
        Ok(Self {
            block_shape: bs,
            grid_map: gm,
            space: self.space,
        })
    }

    /// Pull a `BlockSpec` backward through a broadcast along `bcast_axis`
    /// (producer has unit extent `1` and invariant index on `bcast_axis`).
    pub fn pull_broadcast(&self, bcast_axis: usize) -> Result<Self, String> {
        if bcast_axis >= self.block_shape.len() {
            return Err(format!("broadcast axis {bcast_axis} out of range"));
        }
        let mut out = self.clone();
        out.block_shape[bcast_axis] = 1;
        out.grid_map[bcast_axis] = None;
        Ok(out)
    }
}

/// Shared-memory bank-conflict swizzle width in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Swizzle {
    None,
    B32,
    B64,
    B128,
}

impl Swizzle {
    pub const fn bytes(self) -> u32 {
        match self {
            Self::None => 0,
            Self::B32 => 32,
            Self::B64 => 64,
            Self::B128 => 128,
        }
    }
}

/// Shared-memory physical transform: tiling tuple plus optional swizzle.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SharedTransform {
    pub tiling: Vec<u32>,
    pub swizzle: Swizzle,
}

impl SharedTransform {
    pub fn untiled() -> Self {
        Self {
            tiling: Vec::new(),
            swizzle: Swizzle::None,
        }
    }

    pub fn new(tiling: Vec<u32>, swizzle: Swizzle) -> Result<Self, String> {
        if tiling.contains(&0) {
            return Err(format!("shared tiling must be positive, got {tiling:?}"));
        }
        Ok(Self { tiling, swizzle })
    }

    /// True if every trailing dimension in `multiples` is divisible by
    /// `self.tiling`.
    pub fn divides(&self, multiples: &[u32]) -> bool {
        if self.tiling.len() > multiples.len() {
            return false;
        }
        let off = multiples.len() - self.tiling.len();
        self.tiling
            .iter()
            .zip(&multiples[off..])
            .all(|(&t, &m)| t > 0 && m % t == 0)
    }
}

/// Multi-level suffix-unfolding tiling expression.
///
/// Applying one tile `(t_0, ..., t_{r-1})` unfolds the last `r` dimensions
/// `(d_0, ..., d_{r-1})` into `(d_0 / t_0, ..., d_{r-1} / t_{r-1}, t_0, ...,
/// t_{r-1})`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Tiling {
    pub tiles: Vec<Vec<u32>>,
}

impl Tiling {
    pub fn new(tiles: Vec<Vec<u32>>) -> Result<Self, String> {
        if let Some(first) = tiles.first() {
            let mut last_rank = first.len();
            for tile in &tiles {
                if tile.is_empty() {
                    return Err(String::from("tiling level must be non-empty"));
                }
                if tile.len() > last_rank {
                    return Err(format!(
                        "tiling ranks must be non-increasing, got {tiles:?}"
                    ));
                }
                if tile.contains(&0) {
                    return Err(format!("tiling sizes must be positive, got {tiles:?}"));
                }
                last_rank = tile.len();
            }
        }
        Ok(Self { tiles })
    }

    pub fn base_tile(&self) -> Option<&[u32]> {
        self.tiles.first().map(Vec::as_slice)
    }

    /// Shape of `shape` after applying every tiling level in order.
    pub fn tile_shape(&self, shape: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = shape.to_vec();
        for tile in &self.tiles {
            if tile.len() > cur.len() {
                return Err(format!(
                    "tiling {:?} rank exceeds shape {shape:?}",
                    self.tiles
                ));
            }
            let split = cur.len() - tile.len();
            let mut next = Vec::with_capacity(cur.len() + tile.len());
            next.extend_from_slice(&cur[..split]);
            for (&d, &t) in cur[split..].iter().zip(tile.iter()) {
                if d % t != 0 {
                    return Err(format!(
                        "shape {shape:?} not divisible by tiling {:?}",
                        self.tiles
                    ));
                }
                next.push(d / t);
            }
            next.extend_from_slice(tile);
            cur = next;
        }
        Ok(cur)
    }

    /// Inverse of [`Self::tile_shape`].
    pub fn untile_shape(&self, shape: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = shape.to_vec();
        for tile in self.tiles.iter().rev() {
            let r = tile.len();
            if 2 * r > cur.len() {
                return Err(format!(
                    "tiled shape {shape:?} too short for tiling {:?}",
                    self.tiles
                ));
            }
            let tail = cur.len() - r;
            let mid = tail - r;
            if &cur[tail..] != tile.as_slice() {
                return Err(format!(
                    "tiled shape {shape:?} trailing dims {:?} != {tile:?}",
                    &cur[tail..]
                ));
            }
            let mut next = Vec::with_capacity(cur.len() - r);
            next.extend_from_slice(&cur[..mid]);
            for (&q, &t) in cur[mid..tail].iter().zip(tile.iter()) {
                next.push(q * t);
            }
            cur = next;
        }
        Ok(cur)
    }

    /// Canonicalize redundant levels and leading unit dimensions.
    pub fn canonicalize(&self) -> Self {
        if self.tiles.len() <= 1 {
            return self.clone();
        }
        let mut cur_shape = self.tiles[0].clone();
        let mut out = vec![self.tiles[0].clone()];
        for tile in &self.tiles[1..] {
            let trimmed: Vec<u32> = match tile.iter().position(|&d| d != 1) {
                Some(i) => tile[i..].to_vec(),
                None => vec![1],
            };
            let split = cur_shape.len().saturating_sub(trimmed.len());
            if cur_shape[split..] == trimmed[..] {
                continue;
            }
            cur_shape = trimmed.clone();
            out.push(trimmed);
        }
        Self { tiles: out }
    }

    /// Element strides after applying every tiling level.
    pub fn tile_strides(&self, strides: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = strides.to_vec();
        for tile in &self.tiles {
            if tile.len() > cur.len() {
                return Err(format!("tiling {:?} exceeds stride rank", self.tiles));
            }
            let split = cur.len() - tile.len();
            let mut next = Vec::with_capacity(cur.len() + tile.len());
            next.extend_from_slice(&cur[..split]);
            for (&s, &t) in cur[split..].iter().zip(tile.iter()) {
                next.push(s * t);
            }
            next.extend_from_slice(&cur[split..]);
            cur = next;
        }
        Ok(cur)
    }

    /// Transform logical coordinates into tiled coordinates.
    pub fn tile_indices(&self, indices: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = indices.to_vec();
        for tile in &self.tiles {
            if tile.len() > cur.len() {
                return Err(format!("tiling {:?} exceeds index rank", self.tiles));
            }
            let split = cur.len() - tile.len();
            let mut next = Vec::with_capacity(cur.len() + tile.len());
            next.extend_from_slice(&cur[..split]);
            for (&idx, &t) in cur[split..].iter().zip(tile.iter()) {
                next.push(idx / t);
            }
            for (&idx, &t) in cur[split..].iter().zip(tile.iter()) {
                next.push(idx % t);
            }
            cur = next;
        }
        Ok(cur)
    }

    /// Inverse of [`Self::tile_indices`].
    pub fn untile_indices(&self, indices: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = indices.to_vec();
        for tile in self.tiles.iter().rev() {
            let r = tile.len();
            if 2 * r > cur.len() {
                return Err(format!("tiled index rank too short for {:?}", self.tiles));
            }
            let tail = cur.len() - r;
            let mid = tail - r;
            let mut next = Vec::with_capacity(cur.len() - r);
            next.extend_from_slice(&cur[..mid]);
            for ((&o, &i), &t) in cur[mid..tail]
                .iter()
                .zip(cur[tail..].iter())
                .zip(tile.iter())
            {
                next.push(o * t + i);
            }
            cur = next;
        }
        Ok(cur)
    }

    /// Remove logical dimension `dim` (0-indexed within the base tile) from
    /// every level.
    pub fn remove_dimension(&self, dim: usize) -> Result<Self, String> {
        let first = self
            .tiles
            .first()
            .ok_or_else(|| String::from("cannot remove dimension from empty tiling"))?;
        let base_rank = first.len();
        if dim >= base_rank {
            return Err(format!(
                "dimension {dim} out of range for base rank {base_rank}"
            ));
        }
        let mut dim_in_tile = dim as isize;
        let mut last_rank = base_rank as isize;
        let mut out = Vec::new();
        for t in &self.tiles {
            dim_in_tile -= last_rank - t.len() as isize;
            last_rank = t.len() as isize;
            let mut next = t.clone();
            if dim_in_tile >= 0 {
                next.remove(dim_in_tile as usize);
            }
            if next.is_empty() {
                break;
            }
            out.push(next);
        }
        Ok(Self { tiles: out })
    }
}

/// Partition entry for a warp/simdgroup or lane dimension in [`TiledLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DimPart {
    /// Negative axis index into the tiled suffix.
    Axis(i32),
    /// Value replicated identically across `times` warps or lanes.
    Replicated(u32),
    /// Partial value unreduced across `times` warps or lanes (lazy reduction).
    Unreduced(u32),
}

/// Fragmented register-tile layout mapping logical tensor tiles onto
/// `(warps_in_group, lanes_in_warp, vector_len)` registers per thread.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TiledLayout {
    pub tiling: Tiling,
    pub warp_dims: Vec<DimPart>,
    pub lane_dims: Vec<DimPart>,
    pub vector_dim: i32,
    pub warps_in_group: u32,
    pub warp_size: u32,
}

impl TiledLayout {
    pub fn new(
        tiling: Tiling,
        warp_dims: Vec<DimPart>,
        lane_dims: Vec<DimPart>,
        vector_dim: i32,
        warps_in_group: u32,
        warp_size: u32,
    ) -> Result<Self, String> {
        let base = tiling
            .base_tile()
            .ok_or_else(|| String::from("TiledLayout requires at least one tiling level"))?;
        let tiled = tiling.tile_shape(base)?;
        let suffix_len = tiled.len() - base.len();
        let resolve = |d: i32| -> Result<usize, String> {
            if d >= 0 || (-d as usize) > suffix_len {
                return Err(format!(
                    "partition axis {d} out of tiled suffix range [-{suffix_len}, -1]"
                ));
            }
            Ok(tiled.len() - (-d as usize))
        };
        let mut seen = Vec::new();
        let mut check_unique = |axis: i32| -> Result<u32, String> {
            let pos = resolve(axis)?;
            if seen.contains(&axis) {
                return Err(format!("duplicate partition axis {axis}"));
            }
            seen.push(axis);
            Ok(tiled[pos])
        };
        let mut warp_prod = 1u32;
        for &p in &warp_dims {
            warp_prod *= match p {
                DimPart::Axis(a) => check_unique(a)?,
                DimPart::Replicated(k) | DimPart::Unreduced(k) => k,
            };
        }
        if warp_prod != warps_in_group {
            return Err(format!(
                "warp partition product {warp_prod} != warps_in_group {warps_in_group}"
            ));
        }
        let mut lane_prod = 1u32;
        for &p in &lane_dims {
            lane_prod *= match p {
                DimPart::Axis(a) => check_unique(a)?,
                DimPart::Replicated(k) | DimPart::Unreduced(k) => k,
            };
        }
        if lane_prod != warp_size {
            return Err(format!(
                "lane partition product {lane_prod} != warp_size {warp_size}"
            ));
        }
        let _ = check_unique(vector_dim)?;
        Ok(Self {
            tiling,
            warp_dims,
            lane_dims,
            vector_dim,
            warps_in_group,
            warp_size,
        })
    }

    pub fn base_shape(&self) -> &[u32] {
        self.tiling.base_tile().unwrap_or(&[])
    }

    pub fn suffix_shape(&self) -> Vec<u32> {
        let base = self.base_shape();
        let full = self.tiling.tile_shape(base).unwrap_or_default();
        full[base.len()..].to_vec()
    }

    pub fn vector_length(&self) -> u32 {
        let suf = self.suffix_shape();
        suf[suf.len() - (-self.vector_dim as usize)]
    }

    pub fn has_unreduced(&self) -> bool {
        self.warp_dims
            .iter()
            .chain(self.lane_dims.iter())
            .any(|p| matches!(p, DimPart::Unreduced(_)))
    }

    /// Per-thread register array shape for a logical tile of `shape`.
    pub fn registers_shape(&self, shape: &[u32]) -> Result<Vec<u32>, String> {
        let mut ts = self.tiling.tile_shape(shape)?;
        let n = ts.len();
        for &p in self.warp_dims.iter().chain(self.lane_dims.iter()) {
            if let DimPart::Axis(a) = p {
                ts[n - (-a as usize)] = 1;
            }
        }
        ts[n - (-self.vector_dim as usize)] = 1;
        Ok(ts)
    }

    /// Inverse of [`Self::registers_shape`].
    pub fn from_regs(&self, reg_shape: &[u32]) -> Result<Vec<u32>, String> {
        let suf = self.suffix_shape();
        let mut ts = reg_shape.to_vec();
        let n = ts.len();
        let s = suf.len();
        for &p in self.warp_dims.iter().chain(self.lane_dims.iter()) {
            if let DimPart::Axis(a) = p {
                let off = -a as usize;
                ts[n - off] = suf[s - off];
            }
        }
        let voff = -self.vector_dim as usize;
        ts[n - voff] = suf[s - voff];
        self.tiling.untile_shape(&ts)
    }

    /// Total scalar elements held per thread for `shape`.
    pub fn lane_elems(&self, shape: &[u32]) -> Result<u32, String> {
        let rs = self.registers_shape(shape)?;
        let prod = rs.iter().copied().fold(1u32, u32::saturating_mul);
        Ok(prod.saturating_mul(self.vector_length()))
    }

    /// True if this layout can represent a logical tensor of `shape`.
    pub fn fits_shape(&self, shape: &[u32]) -> bool {
        self.tiling.tile_shape(shape).is_ok()
    }

    /// Hopper `wgmma.mma_async` 64x8 accumulator layout
    /// (`(64,8)(16,8)(8,8)(1,2)`).
    pub fn wgmma() -> Self {
        let tiling = Tiling::new(vec![vec![64, 8], vec![16, 8], vec![8, 8], vec![1, 2]]).unwrap();
        Self::new(
            tiling,
            vec![DimPart::Axis(-8)],
            vec![DimPart::Axis(-4), DimPart::Axis(-3)],
            -1,
            4,
            32,
        )
        .unwrap()
    }

    /// Hopper `wgmma` row-reduced layout (`(64,)(16,)(8,)(1,)` -> 1D row
    /// vector).
    pub fn wgmma_row() -> Self {
        let tiling = Tiling::new(vec![vec![64], vec![16], vec![8], vec![1]]).unwrap();
        Self::new(
            tiling,
            vec![DimPart::Axis(-4)],
            vec![DimPart::Axis(-2), DimPart::Replicated(4)],
            -1,
            4,
            32,
        )
        .unwrap()
    }

    /// Blackwell `tcgen05` 128x8 register transfer layout
    /// (`(128,8)(32,8)(8,8)(1,2)`).
    pub fn tcgen() -> Self {
        let tiling = Tiling::new(vec![vec![128, 8], vec![32, 8], vec![8, 8], vec![1, 2]]).unwrap();
        Self::new(
            tiling,
            vec![DimPart::Axis(-8)],
            vec![DimPart::Axis(-4), DimPart::Axis(-3)],
            -1,
            4,
            32,
        )
        .unwrap()
    }

    /// Apple Metal 4 `matmul2d` 32x32 4-simdgroup (`2x2` simdgroup grid, 8x8
    /// tile, vec2).
    pub fn metal_tile() -> Self {
        let tiling = Tiling::new(vec![vec![32, 32], vec![16, 16], vec![8, 8], vec![1, 2]]).unwrap();
        Self::new(
            tiling,
            vec![DimPart::Axis(-8), DimPart::Axis(-7)],
            vec![DimPart::Axis(-4), DimPart::Axis(-3)],
            -1,
            4,
            32,
        )
        .unwrap()
    }

    /// Apple Metal 4 `matmul2d` row-reduced cooperative tensor (`32` rows
    /// across 4 simdgroups).
    pub fn metal_row() -> Self {
        let tiling = Tiling::new(vec![vec![32], vec![16], vec![8], vec![1]]).unwrap();
        Self::new(
            tiling,
            vec![DimPart::Axis(-4), DimPart::Replicated(2)],
            vec![DimPart::Axis(-2), DimPart::Replicated(4)],
            -1,
            4,
            32,
        )
        .unwrap()
    }

    /// True if register values in `self` can transfer to `target` within the
    /// same warp/simdgroup without cross-warp synchronization or shared-memory
    /// roundtrips (Mosaic `is_transferable`).
    pub fn is_transferable(&self, target: &TiledLayout) -> bool {
        if self == target {
            return true;
        }
        if self.warps_in_group != target.warps_in_group
            || self.warp_size != target.warp_size
            || self.has_unreduced() != target.has_unreduced()
        {
            return false;
        }
        let s_elems: u32 = self.base_shape().iter().copied().product();
        let t_elems: u32 = target.base_shape().iter().copied().product();
        if s_elems != t_elems || self.warp_dims != target.warp_dims {
            return false;
        }
        let s_rep: u32 = self
            .lane_dims
            .iter()
            .filter_map(|p| match p {
                DimPart::Replicated(k) => Some(*k),
                _ => None,
            })
            .product();
        let t_rep: u32 = target
            .lane_dims
            .iter()
            .filter_map(|p| match p {
                DimPart::Replicated(k) => Some(*k),
                _ => None,
            })
            .product();
        s_rep >= t_rep
    }
}

/// Symbolic register-layout expression for algebraic inference across
/// reductions, transposes, reshapes, and axis collapses (Mosaic
/// `equations.py`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutExpr {
    Var(u32),
    Const(TiledLayout),
    Reduce {
        src: Box<LayoutExpr>,
        axis: usize,
    },
    Transpose {
        src: Box<LayoutExpr>,
    },
    Reshape {
        src: Box<LayoutExpr>,
        shape: Vec<u32>,
    },
    Collapse {
        src: Box<LayoutExpr>,
        axes: Vec<usize>,
    },
}

impl LayoutExpr {
    /// Evaluate this symbolic expression under `env`, returning `Ok(None)`
    /// when a referenced variable is still unbound.
    pub fn eval(&self, env: &BTreeMap<u32, TiledLayout>) -> Result<Option<TiledLayout>, String> {
        match self {
            Self::Var(id) => Ok(env.get(id).cloned()),
            Self::Const(layout) => Ok(Some(layout.clone())),
            Self::Reduce { src, axis } => {
                let Some(base) = src.eval(env)? else {
                    return Ok(None);
                };
                if base.base_shape().len() == 2 && *axis == 1 {
                    let row = if base == TiledLayout::metal_tile() {
                        TiledLayout::metal_row()
                    } else {
                        TiledLayout::wgmma_row()
                    };
                    return Ok(Some(row));
                }
                let reduced = base.tiling.remove_dimension(*axis)?;
                if reduced.base_tile().is_none() {
                    return Err(String::from("reduce produced empty tiling"));
                }
                let mut out = base.clone();
                out.tiling = reduced;
                Ok(Some(out))
            }
            Self::Transpose { src } => {
                let Some(base) = src.eval(env)? else {
                    return Ok(None);
                };
                let tiles: Vec<Vec<u32>> = base
                    .tiling
                    .tiles
                    .iter()
                    .map(|t| {
                        let mut v = t.clone();
                        v.reverse();
                        v
                    })
                    .collect();
                let mut out = base.clone();
                out.tiling = Tiling::new(tiles)?;
                Ok(Some(out))
            }
            Self::Reshape { src, shape } => {
                let Some(base) = src.eval(env)? else {
                    return Ok(None);
                };
                if !base.fits_shape(shape) {
                    return Err(format!(
                        "reshape target {shape:?} incompatible with layout base {:?}",
                        base.base_shape()
                    ));
                }
                Ok(Some(base))
            }
            Self::Collapse { src, axes } => {
                let Some(base) = src.eval(env)? else {
                    return Ok(None);
                };
                let rank = base.base_shape().len();
                for &ax in axes {
                    if ax >= rank {
                        return Err(format!("collapse axis {ax} >= rank {rank}"));
                    }
                }
                Ok(Some(base))
            }
        }
    }
}

/// Tree describing on-chip shared-memory allocations with explicit lifetime
/// aliasing (`Union`) and 8-byte `mbarrier` alignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SharedNode {
    Buffer {
        name: &'static str,
        bytes: u32,
        align: u32,
    },
    Barrier {
        name: &'static str,
        count: u32,
    },
    Seq(Vec<SharedNode>),
    Union(Vec<SharedNode>),
}

/// Resolved byte offset and span of one named shared-memory object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedAlloc {
    pub name: &'static str,
    pub offset: u32,
    pub bytes: u32,
}

/// Verified static shared-memory layout with total footprint and per-object
/// offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedPlan {
    pub total_bytes: u32,
    pub allocs: Vec<SharedAlloc>,
}

const MBARRIER_BYTES: u32 = 8;

fn align_up(v: u32, align: u32) -> u32 {
    let a = align.max(1);
    let rem = v % a;
    if rem == 0 { v } else { v + (a - rem) }
}

fn layout_node(node: &SharedNode, base: u32, allocs: &mut Vec<SharedAlloc>) -> Result<u32, String> {
    match node {
        SharedNode::Buffer { name, bytes, align } => {
            let off = align_up(base, (*align).max(16));
            allocs.push(SharedAlloc {
                name,
                offset: off,
                bytes: *bytes,
            });
            Ok(off + *bytes)
        }
        SharedNode::Barrier { name, count } => {
            if !base.is_multiple_of(MBARRIER_BYTES) {
                return Err(format!(
                    "barrier '{name}' misaligned at {base}B (must be multiple of {MBARRIER_BYTES}B)"
                ));
            }
            let bytes = count.saturating_mul(MBARRIER_BYTES);
            allocs.push(SharedAlloc {
                name,
                offset: base,
                bytes,
            });
            Ok(base + bytes)
        }
        SharedNode::Seq(items) => {
            let mut cur = base;
            for item in items {
                cur = layout_node(item, cur, allocs)?;
            }
            Ok(cur)
        }
        SharedNode::Union(branches) => {
            let mut hi = base;
            for branch in branches {
                let end = layout_node(branch, base, allocs)?;
                if end > hi {
                    hi = end;
                }
            }
            Ok(hi)
        }
    }
}

impl SharedPlan {
    /// Compile `root` and verify total footprint fits within `limit_bytes`.
    pub fn compile(root: &SharedNode, limit_bytes: u32) -> Result<Self, String> {
        let mut allocs = Vec::new();
        let total_bytes = layout_node(root, 0, &mut allocs)?;
        if total_bytes > limit_bytes {
            return Err(format!(
                "shared memory footprint {total_bytes}B exceeds hardware limit {limit_bytes}B"
            ));
        }
        Ok(Self {
            total_bytes,
            allocs,
        })
    }

    pub fn offset(&self, name: &str) -> Option<u32> {
        self.allocs
            .iter()
            .find(|a| a.name == name)
            .map(|a| a.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiling_algebra() {
        let w = TiledLayout::wgmma();
        assert_eq!(
            w.registers_shape(&[128, 128]).unwrap(),
            vec![2, 16, 1, 1, 2, 1, 1, 1, 1, 1]
        );
        assert_eq!(w.vector_length(), 2);
        assert_eq!(w.lane_elems(&[128, 128]).unwrap(), 128);
        assert_eq!(
            w.from_regs(&[2, 16, 1, 1, 2, 1, 1, 1, 1, 1]).unwrap(),
            vec![128, 128]
        );
        // Round-trip tile/untile indices.
        let idx = w.tiling.tile_indices(&[73, 19]).unwrap();
        assert_eq!(w.tiling.untile_indices(&idx).unwrap(), vec![73, 19]);

        let m = TiledLayout::metal_tile();
        assert_eq!(m.lane_elems(&[32, 32]).unwrap(), 8);
        assert_eq!(m.lane_elems(&[64, 64]).unwrap(), 32);

        let b = TiledLayout::tcgen();
        assert_eq!(b.lane_elems(&[128, 128]).unwrap(), 128);
        assert!(TiledLayout::wgmma_row().fits_shape(&[64]));
        assert!(TiledLayout::metal_row().fits_shape(&[32]));
    }

    #[test]
    fn snake_pullback() {
        // Serpentine planar_snake visits every (m, n) tile exactly once and
        // reverses on odd panels so adjacent tiles share an edge.
        let mut seen = Vec::new();
        for lin in 0..12u32 {
            seen.push(planar_snake(lin, 4, 3, false, 2));
        }
        assert_eq!(seen.len(), 12);
        // Panel 0 (m in 0..2): n ascends 0 -> 1 -> 2; Panel 1 (m in 2..4): n
        // descends 2 -> 1 -> 0.
        assert_eq!(seen[0], (0, 0));
        assert_eq!(seen[5], (1, 2));
        assert_eq!(seen[6], (2, 2));
        assert_eq!(seen[11], (3, 0));

        // BlockSpec pullback through transpose and broadcast + in-bounds proof.
        let spec = BlockSpec::new(vec![64, 128], vec![Some(0), Some(1)], MemorySpace::Global);
        assert!(spec.in_bounds(&[4096, 256]));
        assert!(!spec.in_bounds(&[4096, 300]));
        assert!(spec.is_invariant(2));
        assert!(!spec.is_invariant(1));
        let tr = spec.pull_transpose(&[1, 0]).unwrap();
        assert_eq!(tr.block_shape, vec![128, 64]);
        let bc = spec.pull_broadcast(1).unwrap();
        assert_eq!(bc.block_shape, vec![64, 1]);
        assert!(bc.is_invariant(1));
    }

    #[test]
    fn union_arena() {
        let tree = SharedNode::Seq(vec![
            SharedNode::Union(vec![
                SharedNode::Seq(vec![
                    SharedNode::Buffer {
                        name: "a_stage",
                        bytes: 16_384,
                        align: 128,
                    },
                    SharedNode::Buffer {
                        name: "b_stage",
                        bytes: 16_384,
                        align: 128,
                    },
                ]),
                SharedNode::Buffer {
                    name: "epilogue",
                    bytes: 16_384,
                    align: 128,
                },
            ]),
            SharedNode::Barrier {
                name: "stage_mbar",
                count: 4,
            },
        ]);
        let plan = SharedPlan::compile(&tree, 64 * 1024).unwrap();
        assert_eq!(plan.offset("a_stage"), Some(0));
        assert_eq!(plan.offset("epilogue"), Some(0));
        assert_eq!(plan.offset("b_stage"), Some(16_384));
        assert_eq!(plan.offset("stage_mbar"), Some(32_768));
        assert_eq!(plan.total_bytes, 32_800);
        // Exceeding hardware limit fails at compile time.
        assert!(SharedPlan::compile(&tree, 32 * 1024).is_err());
    }
}
