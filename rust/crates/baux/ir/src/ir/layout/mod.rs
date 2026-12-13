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

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub mod nest;
mod tiled;
mod tiling;

pub use nest::{FlatLayout, TileKind, TupleMorph, classify_tile, prefix_prod};
pub use tiled::{DimPart, LayoutExpr, TiledLayout};
pub use tiling::Tiling;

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
mod tests;
