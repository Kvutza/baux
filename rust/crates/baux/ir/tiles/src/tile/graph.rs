//! Typed SSA tile values, buffered pipeline references, composable tile
//! operations, and [`TileGraph`] container.

use alloc::vec::Vec;

use super::super::layout::{BlockSpec, MemorySpace, SharedNode};
use super::super::uop::{AttnMask, DType, Dim, Expr, ReduceOp, ScalarParam};
use super::target::{GridPolicy, TileRole, TileTarget, WarpRole};

/// Hardware-asymmetry and block-mask lowering hints populated by [`opt_graph`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileHints {
    pub mask: AttnMask,
    /// Conditional online-softmax rescaling slack (`[ZHS+26]`, `Some(8.0)`).
    pub rescale_tau: Option<f32>,
    /// Fraction of `exp2` lanes emulated in FMA (`[ZHS+26]`, `0.0..=0.25`).
    pub exp2_fma_frac: f32,
    /// True when spare SRAM/TMEM allowed de-aliasing `Union` -> `Seq`.
    pub dealiased: bool,
}

impl Default for TileHints {
    fn default() -> Self {
        Self {
            mask: AttnMask::None,
            rescale_tau: None,
            exp2_fma_frac: 0.0,
            dealiased: false,
        }
    }
}

/// SSA handle for a typed tile value inside a [`TileGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileVal(pub u32);

/// Static tile type: concrete tile dimensions (where known), dtype, and memory
/// space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileType {
    pub name: &'static str,
    pub shape: Vec<u32>,
    pub dtype: DType,
    pub space: MemorySpace,
}

impl TileType {
    pub fn bytes(&self) -> u32 {
        let elems = self.shape.iter().copied().fold(1u32, u32::saturating_mul);
        elems.saturating_mul(self.dtype.bytes())
    }
}

/// Pipeline operand buffering classification derived from [`BlockSpec`] and
/// [`TileTarget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferMode {
    /// Loop-invariant operand hoisted outside the stage loop (e.g. `Q`).
    Hoisted,
    /// Direct unified-memory view with zero shared staging (Apple Metal 4).
    DirectGlobal,
    /// Multi-stage circular shared-memory ring buffer (`slots` stages).
    RingStaged { slots: u32, in_bounds: bool },
}

/// Pipelined tensor reference pairing a [`TileVal`] with its [`BlockSpec`] and
/// classified [`BufferMode`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferedRef {
    pub val: TileVal,
    pub spec: BlockSpec,
    pub mode: BufferMode,
}

impl BufferedRef {
    /// Classify a windowed operand along `loop_axis` for `target`.
    pub fn classify(
        val: TileVal,
        spec: BlockSpec,
        loop_axis: usize,
        full_shape: &[u32],
        stages: u32,
        target: TileTarget,
    ) -> Self {
        let mode = if spec.is_invariant(loop_axis) {
            BufferMode::Hoisted
        } else if target.direct_mma() && spec.space == MemorySpace::Global {
            BufferMode::DirectGlobal
        } else {
            BufferMode::RingStaged {
                slots: stages.max(1),
                in_bounds: spec.in_bounds(full_shape),
            }
        };
        Self { val, spec, mode }
    }
}

/// Generic pipeline phase callbacks (Mosaic `emit_pipeline` structure).
#[derive(Clone, Debug, PartialEq)]
pub enum PipelineCb {
    /// Runs once before the stage loop (e.g., hoisting invariant `Q`).
    Prologue(Vec<TileOp>),
    /// Runs inside each pipelined stage iteration.
    Body(Vec<TileOp>),
    /// Runs after the stage loop drains (e.g., normalization and store).
    Epilogue(Vec<TileOp>),
    /// Overlapped multi-GPU remote send into peer `MemorySpace::Remote` with
    /// `delay_release` step overlap (`collective_matmul_mgpu`).
    RemoteSend {
        peer_axis: &'static str,
        delay_release: u32,
        ops: Vec<TileOp>,
    },
}

/// Composable tile operations inside a [`TileGraph`].
#[derive(Clone, Debug, PartialEq)]
pub enum TileOp {
    /// Asynchronous bulk copy (`Global <-> Shared`, or direct view on Metal 4).
    AsyncCopy {
        src: TileVal,
        dst: TileVal,
        barrier: Option<&'static str>,
        collective: bool,
    },
    /// Matrix multiply-accumulate `dst = (acc ? acc : 0) + op(lhs) @ op(rhs)`.
    Mma {
        dst: TileVal,
        lhs: TileVal,
        rhs: TileVal,
        acc: Option<TileVal>,
        trans_a: bool,
        trans_b: bool,
        relax_fp: bool,
    },
    /// Register-resident tile reduction along `axis` (`0` = column, `1` = row).
    Reduce {
        dst: TileVal,
        src: TileVal,
        axis: usize,
        op: ReduceOp,
    },
    /// Register-resident elementwise expression with optional broadcast inputs.
    Map {
        dst: TileVal,
        inputs: Vec<TileVal>,
        expr: Expr,
    },
    /// Register-resident elementwise precision cast (e.g. `f32 -> bf16/f16`).
    Cast {
        dst: TileVal,
        src: TileVal,
        to: DType,
    },
    /// Explicit register/memory layout conversion (inserted only when solver
    /// requires it).
    Relayout { dst: TileVal, src: TileVal },
    /// Multi-stage pipelined loop with optional producer/consumer role
    /// specialization, double-buffered accumulator slots (`acc_slots`),
    /// ping-pong Tensor-Core/ALU schedule barrier, and explicit loop-carried
    /// `(init, state)` recurrence pairs.
    StageLoop {
        label: &'static str,
        trip_dim: Dim,
        step: u32,
        stages: u32,
        acc_slots: u32,
        ping_pong: bool,
        carried: Vec<(TileVal, TileVal)>,
        roles: Vec<(TileRole, Vec<TileOp>)>,
    },
    /// Indirect indexed read `dst = src[index]` (zero atomics).
    Gather {
        dst: TileVal,
        src: TileVal,
        index: TileVal,
    },
    /// Dynamic ragged loop bounded by device buffer `bounds`. When `hi_off` is
    /// `true`, iterates `bounds[row]..bounds[row + 1]`; otherwise
    /// `0..bounds[row]`.
    RangeLoop {
        label: &'static str,
        bounds: TileVal,
        hi_off: bool,
        roles: Vec<(TileRole, Vec<TileOp>)>,
    },
    /// Stable, NaN-safe ordered selection of `k` elements along rows returning
    /// `(val_dst, idx_dst)`.
    Select {
        val_dst: TileVal,
        idx_dst: TileVal,
        src: TileVal,
        k: Dim,
        largest: bool,
    },
    /// Fine-grained single-warp specialization (`@plgpu.warp_map`) partitioning
    /// warps within a warp-group across `Tma`, `Mma`, and `Store` roles.
    WarpMap(Vec<(WarpRole, Vec<TileOp>)>),
    /// Overlapped multi-GPU remote send (`Shared`/`Reg` -> `Remote`) with
    /// `delay_release` pipeline steps overlapping NVLink/Multimem transfers.
    RemoteSend {
        src: TileVal,
        dst: TileVal,
        peer_axis: &'static str,
        delay_release: u32,
    },
    /// On-device cycle-accurate profiling region (`ctx.named_region`).
    ProfileRegion {
        name: &'static str,
        body: Vec<TileOp>,
    },
}

/// Complete composable tile kernel graph.
#[derive(Clone, Debug, PartialEq)]
pub struct TileGraph {
    pub name: &'static str,
    pub grid: GridPolicy,
    pub dims: Vec<&'static str>,
    pub scalars: Vec<ScalarParam>,
    pub values: Vec<TileType>,
    pub sym_shapes: Vec<Vec<Dim>>,
    pub shared_tree: SharedNode,
    pub ops: Vec<TileOp>,
    pub hints: TileHints,
}

impl TileGraph {
    pub fn new(name: &'static str, grid: GridPolicy) -> Self {
        Self {
            name,
            grid,
            dims: Vec::new(),
            scalars: Vec::new(),
            values: Vec::new(),
            sym_shapes: Vec::new(),
            shared_tree: SharedNode::Seq(Vec::new()),
            ops: Vec::new(),
            hints: TileHints::default(),
        }
    }

    pub fn sym_val(
        &mut self,
        name: &'static str,
        sym: Vec<Dim>,
        shape: Vec<u32>,
        dtype: DType,
        space: MemorySpace,
    ) -> TileVal {
        let id = self.values.len() as u32;
        self.values.push(TileType {
            name,
            shape,
            dtype,
            space,
        });
        self.sym_shapes.push(sym);
        TileVal(id)
    }

    pub fn val(
        &mut self,
        name: &'static str,
        shape: Vec<u32>,
        dtype: DType,
        space: MemorySpace,
    ) -> TileVal {
        self.sym_val(name, Vec::new(), shape, dtype, space)
    }

    pub fn sym_shape(&self, v: TileVal) -> &[Dim] {
        self.sym_shapes.get(v.0 as usize).map_or(&[], Vec::as_slice)
    }

    pub fn ty(&self, v: TileVal) -> &TileType {
        &self.values[v.0 as usize]
    }
}
