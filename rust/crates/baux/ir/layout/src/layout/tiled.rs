//! Fragmented register layouts (`TiledLayout`) and symbolic layout inference
//! (`LayoutExpr`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::tiling::Tiling;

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
