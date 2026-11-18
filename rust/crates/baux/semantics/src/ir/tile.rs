//! Composable tile-graph intermediate representation, constraint-based layout
//! inference solver, and multi-target lowering (`#![no_std]`).
//!
//! Replaces opaque macro-op templates with six composable tile primitives
//! (`AsyncCopy`, `Mma`, `Reduce`, `Map`, `Cast`, `Relayout`) inside explicit
//! persistent/pipelined [`StageLoop`] regions with producer/consumer
//! [`TileRole`] register budgets and [`ProfileRegion`] annotations.
//!
//! Layout inference follows a fuel-bounded constraint propagation solver over
//! [`MemorySpace`] (`Global`, `Shared`, `Reg`, `Tensor`), propagating
//! [`TiledLayout`] and [`SharedTransform`] across `Mma -> Reduce -> Map -> Mma`
//! chains (FlashAttention, GEMM+epilogue, and fused on-chip Polar Express) and
//! verifying `Divides` and `SharedPlan` SRAM budgets at compile time.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::layout::{
    BlockSpec, MemorySpace, SharedNode, SharedPlan, SharedTransform, Swizzle, TiledLayout,
};
use super::uop::{DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule};

/// Hardware target controlling native MMA layouts, SRAM limits, and
/// asynchronous pipeline capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileTarget {
    /// Apple Metal 4 (`mpp::tensor_ops::matmul2d` + `cooperative_tensor`, 32 KB
    /// SRAM).
    Metal4 { simdgroups: u32, sram_bytes: u32 },
    /// NVIDIA Hopper (`sm_90`: `wgmma` + TMA + `setmaxregister`, 227 KB SRAM).
    HopperSm90 { sram_bytes: u32 },
    /// NVIDIA Blackwell (`sm_100`: `tcgen05` + TMEM + collective TMA, 227 KB
    /// SRAM).
    BlackwellSm100 { sram_bytes: u32, collective: bool },
}

impl TileTarget {
    pub const fn metal_apple() -> Self {
        Self::Metal4 {
            simdgroups: 4,
            sram_bytes: 32 * 1024,
        }
    }

    pub const fn hopper() -> Self {
        Self::HopperSm90 {
            sram_bytes: 227 * 1024,
        }
    }

    pub const fn blackwell(collective: bool) -> Self {
        Self::BlackwellSm100 {
            sram_bytes: 227 * 1024,
            collective,
        }
    }

    pub const fn sram_limit(self) -> u32 {
        match self {
            Self::Metal4 { sram_bytes, .. }
            | Self::HopperSm90 { sram_bytes }
            | Self::BlackwellSm100 { sram_bytes, .. } => sram_bytes,
        }
    }

    pub fn mma_layout(self) -> TiledLayout {
        match self {
            Self::Metal4 { .. } => TiledLayout::metal_tile(),
            Self::HopperSm90 { .. } => TiledLayout::wgmma(),
            Self::BlackwellSm100 { .. } => TiledLayout::tcgen(),
        }
    }

    pub fn row_layout(self) -> TiledLayout {
        match self {
            Self::Metal4 { .. } => TiledLayout::metal_row(),
            Self::HopperSm90 { .. } | Self::BlackwellSm100 { .. } => TiledLayout::wgmma_row(),
        }
    }

    pub fn shared_tf(self, dtype: DType) -> SharedTransform {
        match self {
            Self::Metal4 { .. } => SharedTransform::untiled(),
            Self::HopperSm90 { .. } => {
                let sw_elems = (128 / dtype.bytes().max(1)).max(8);
                SharedTransform::new(vec![64, sw_elems], Swizzle::B128).unwrap()
            }
            Self::BlackwellSm100 { .. } => {
                let sw_elems = (128 / dtype.bytes().max(1)).max(8);
                SharedTransform::new(vec![8, sw_elems], Swizzle::B128).unwrap()
            }
        }
    }

    /// True if MMA operands can read directly from `Global` device tensors
    /// without explicit shared-memory staging (Apple Silicon cache hierarchy).
    pub const fn direct_mma(self) -> bool {
        matches!(self, Self::Metal4 { .. })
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

/// Warp-group / simdgroup role specialization with asymmetric register budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileRole {
    /// All threads participate uniformly (Apple Metal 4 default).
    Unified,
    /// Compute warp-groups with elevated register allocation (e.g. 232 regs).
    Compute { groups: u32, max_regs: u32 },
    /// Asynchronous TMA / copy warp-group with reduced register allocation
    /// (e.g. 40 regs).
    Transfer { groups: u32, max_regs: u32 },
    /// Dedicated epilogue / TMA-store warp-group (Blackwell 3-stage pipeline).
    Store { groups: u32, max_regs: u32 },
}

/// Fine-grained single-warp specialization role inside a warp-group
/// (`@plgpu.warp_map`), e.g. 1 TMA warp, 1 `tcgen05` MMA warp, and 4 store
/// warps on Blackwell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpRole {
    Tma,
    Mma,
    Store,
}

/// Grid launch policy: standard tiled grid, persistent static-SM loop, or
/// hardware dynamic work-stealing grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridPolicy {
    /// Standard tiled grid over symbolic `(x, y, z)` extents.
    Tiled { x: Dim, y: Dim, z: Dim },
    /// Persistent kernel with fixed `sm_count` blocks looping over logical
    /// tiles.
    Persistent {
        sm_count: u32,
        m_dim: Dim,
        n_dim: Dim,
        group_m: u32,
        cluster_x: u32,
    },
    /// Hardware work-stealing dynamic grid (`clusterlaunchcontrol` on
    /// Blackwell, atomic work queue on Hopper) with serpentine `planar_snake`
    /// traversal.
    Dynamic {
        m_dim: Dim,
        n_dim: Dim,
        minor_m: bool,
        snake_w: u32,
        cluster_x: u32,
    },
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
    /// specialization, double-buffered accumulator slots (`acc_slots`), and
    /// ping-pong Tensor-Core/ALU schedule barrier.
    StageLoop {
        label: &'static str,
        trip_dim: Dim,
        step: u32,
        stages: u32,
        acc_slots: u32,
        ping_pong: bool,
        roles: Vec<(TileRole, Vec<TileOp>)>,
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
    pub values: Vec<TileType>,
    pub shared_tree: SharedNode,
    pub ops: Vec<TileOp>,
}

impl TileGraph {
    pub fn new(name: &'static str, grid: GridPolicy) -> Self {
        Self {
            name,
            grid,
            values: Vec::new(),
            shared_tree: SharedNode::Seq(Vec::new()),
            ops: Vec::new(),
        }
    }

    pub fn val(
        &mut self,
        name: &'static str,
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
        TileVal(id)
    }

    pub fn ty(&self, v: TileVal) -> &TileType {
        &self.values[v.0 as usize]
    }
}

/// Algebraic layout constraint generated from a [`TileGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Constraint {
    /// Two register values must share the same [`TiledLayout`].
    EqualsReg(TileVal, TileVal),
    /// Pin a register value to a specific [`TiledLayout`].
    PinReg(TileVal, TiledLayout),
    /// Pin a shared-memory value to a [`SharedTransform`].
    PinShared(TileVal, SharedTransform),
    /// `src` must be relayout-compatible with `dst` (same layout = zero cost).
    Relayout { src: TileVal, dst: TileVal },
    /// `small` is the reduction of `large` along `axis`.
    ReduceRel {
        large: TileVal,
        small: TileVal,
        axis: usize,
    },
    /// Shared-memory tile `var` must divide `multiples`.
    Divides { var: TileVal, multiples: Vec<u32> },
}

/// Solved register layouts, shared transforms, relayout edges, and verified
/// on-chip SRAM allocation plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutSolution {
    pub reg_layouts: BTreeMap<TileVal, TiledLayout>,
    pub shared_transforms: BTreeMap<TileVal, SharedTransform>,
    pub relayout_edges: Vec<(TileVal, TileVal)>,
    pub shared_plan: SharedPlan,
    pub iterations: u32,
}

fn collect_constraints(
    g: &TileGraph,
    ops: &[TileOp],
    target: TileTarget,
    out: &mut Vec<Constraint>,
) -> Result<(), String> {
    let mma_layout = target.mma_layout();
    let row_layout = target.row_layout();
    for op in ops {
        match op {
            TileOp::AsyncCopy { src, dst, .. } => {
                let s_ty = g.ty(*src);
                let d_ty = g.ty(*dst);
                if d_ty.space == MemorySpace::Shared {
                    let tf = target.shared_tf(d_ty.dtype);
                    out.push(Constraint::PinShared(*dst, tf));
                    out.push(Constraint::Divides {
                        var: *dst,
                        multiples: d_ty.shape.clone(),
                    });
                } else if s_ty.space == MemorySpace::Shared {
                    let tf = target.shared_tf(s_ty.dtype);
                    out.push(Constraint::PinShared(*src, tf));
                    out.push(Constraint::Divides {
                        var: *src,
                        multiples: s_ty.shape.clone(),
                    });
                }
            }
            TileOp::Mma {
                dst, lhs, rhs, acc, ..
            } => {
                let d_ty = g.ty(*dst);
                if d_ty.space == MemorySpace::Reg {
                    if !mma_layout.fits_shape(&d_ty.shape) {
                        return Err(format!(
                            "{}: MMA destination '{}' shape {:?} incompatible with target base tile {:?}",
                            g.name,
                            d_ty.name,
                            d_ty.shape,
                            mma_layout.base_shape()
                        ));
                    }
                    out.push(Constraint::PinReg(*dst, mma_layout.clone()));
                }
                if let Some(a) = acc
                    && g.ty(*a).space == MemorySpace::Reg
                    && d_ty.space == MemorySpace::Reg
                {
                    out.push(Constraint::EqualsReg(*a, *dst));
                }
                for &in_v in &[lhs, rhs] {
                    let ity = g.ty(*in_v);
                    match ity.space {
                        MemorySpace::Reg => {
                            out.push(Constraint::PinReg(*in_v, mma_layout.clone()));
                        }
                        MemorySpace::Shared => {
                            let tf = target.shared_tf(ity.dtype);
                            out.push(Constraint::PinShared(*in_v, tf));
                            out.push(Constraint::Divides {
                                var: *in_v,
                                multiples: ity.shape.clone(),
                            });
                        }
                        MemorySpace::Global if !target.direct_mma() => {
                            return Err(format!(
                                "{}: target {:?} requires Shared/Reg staging for MMA operand '{}'",
                                g.name, target, ity.name
                            ));
                        }
                        _ => {}
                    }
                }
            }
            TileOp::Reduce { dst, src, axis, .. } => {
                out.push(Constraint::ReduceRel {
                    large: *src,
                    small: *dst,
                    axis: *axis,
                });
                if *axis == 1 && g.ty(*dst).space == MemorySpace::Reg {
                    out.push(Constraint::PinReg(*dst, row_layout.clone()));
                }
            }
            TileOp::Map { dst, inputs, .. } => {
                let d_shape = &g.ty(*dst).shape;
                for &iv in inputs {
                    let ity = g.ty(iv);
                    if ity.space == MemorySpace::Reg && g.ty(*dst).space == MemorySpace::Reg {
                        if ity.shape == *d_shape {
                            out.push(Constraint::EqualsReg(iv, *dst));
                        } else if ity.shape.len() == 1
                            && d_shape.len() == 2
                            && ity.shape[0] == d_shape[0]
                        {
                            // Row-broadcast operand (e.g. online softmax m_i /
                            // alpha).
                            out.push(Constraint::PinReg(iv, row_layout.clone()));
                        }
                    }
                }
            }
            TileOp::Cast { dst, src, .. } => {
                if g.ty(*src).space == MemorySpace::Reg && g.ty(*dst).space == MemorySpace::Reg {
                    out.push(Constraint::EqualsReg(*src, *dst));
                }
            }
            TileOp::Relayout { dst, src } => {
                out.push(Constraint::Relayout {
                    src: *src,
                    dst: *dst,
                });
            }
            TileOp::StageLoop { roles, .. } => {
                for (_, body) in roles {
                    collect_constraints(g, body, target, out)?;
                }
            }
            TileOp::WarpMap(lanes) => {
                for (_, body) in lanes {
                    collect_constraints(g, body, target, out)?;
                }
            }
            TileOp::RemoteSend { src, dst, .. } => {
                let s_ty = g.ty(*src);
                let d_ty = g.ty(*dst);
                if d_ty.space != MemorySpace::Remote {
                    return Err(format!(
                        "{}: RemoteSend dst '{}' must reside in MemorySpace::Remote",
                        g.name, d_ty.name
                    ));
                }
                if s_ty.space == MemorySpace::Shared {
                    let tf = target.shared_tf(s_ty.dtype);
                    out.push(Constraint::PinShared(*src, tf));
                    out.push(Constraint::Divides {
                        var: *src,
                        multiples: s_ty.shape.clone(),
                    });
                }
            }
            TileOp::ProfileRegion { body, .. } => {
                collect_constraints(g, body, target, out)?;
            }
        }
    }
    Ok(())
}

/// Fuel-bounded constraint solver assigning compatible register
/// [`TiledLayout`]s, shared-memory [`SharedTransform`]s, and verified
/// [`SharedPlan`] SRAM offsets.
pub fn solve_layouts(g: &TileGraph, target: TileTarget) -> Result<LayoutSolution, String> {
    const MAX_FUEL: u32 = 10_000;
    let shared_plan = SharedPlan::compile(&g.shared_tree, target.sram_limit())?;
    let mut constraints = Vec::new();
    collect_constraints(g, &g.ops, target, &mut constraints)?;

    let mut reg_layouts: BTreeMap<TileVal, TiledLayout> = BTreeMap::new();
    let mut shared_transforms: BTreeMap<TileVal, SharedTransform> = BTreeMap::new();
    let mut relayout_edges: Vec<(TileVal, TileVal)> = Vec::new();

    let mut iterations = 0u32;
    let mut changed = true;
    while changed && iterations < MAX_FUEL {
        changed = false;
        iterations += 1;
        for c in &constraints {
            match c {
                Constraint::PinReg(v, layout) => {
                    if let Some(prev) = reg_layouts.get(v) {
                        if prev != layout {
                            return Err(format!(
                                "{}: conflicting register layouts for '{}': {prev:?} vs {layout:?}",
                                g.name,
                                g.ty(*v).name
                            ));
                        }
                    } else {
                        reg_layouts.insert(*v, layout.clone());
                        changed = true;
                    }
                }
                Constraint::PinShared(v, tf) => {
                    if let Some(prev) = shared_transforms.get(v) {
                        if prev != tf {
                            return Err(format!(
                                "{}: conflicting shared transforms for '{}': {prev:?} vs {tf:?}",
                                g.name,
                                g.ty(*v).name
                            ));
                        }
                    } else {
                        shared_transforms.insert(*v, tf.clone());
                        changed = true;
                    }
                }
                Constraint::EqualsReg(a, b) => {
                    match (reg_layouts.get(a).cloned(), reg_layouts.get(b).cloned()) {
                        (Some(la), None) => {
                            reg_layouts.insert(*b, la);
                            changed = true;
                        }
                        (None, Some(lb)) => {
                            reg_layouts.insert(*a, lb);
                            changed = true;
                        }
                        (Some(la), Some(lb)) if la != lb => {
                            return Err(format!(
                                "{}: incompatible register layouts between '{}' and '{}'",
                                g.name,
                                g.ty(*a).name,
                                g.ty(*b).name
                            ));
                        }
                        _ => {}
                    }
                }
                Constraint::ReduceRel { large, small, .. } => {
                    if !reg_layouts.contains_key(large) && g.ty(*large).space == MemorySpace::Reg {
                        reg_layouts.insert(*large, target.mma_layout());
                        changed = true;
                    }
                    if !reg_layouts.contains_key(small) && g.ty(*small).space == MemorySpace::Reg {
                        reg_layouts.insert(*small, target.row_layout());
                        changed = true;
                    }
                }
                Constraint::Relayout { src, dst } => {
                    if let (Some(ls), Some(ld)) = (reg_layouts.get(src), reg_layouts.get(dst))
                        && ls != ld
                        && !relayout_edges.contains(&(*src, *dst))
                    {
                        relayout_edges.push((*src, *dst));
                    }
                }
                Constraint::Divides { var, multiples } => {
                    if let Some(tf) = shared_transforms.get(var)
                        && !tf.divides(multiples)
                    {
                        return Err(format!(
                            "{}: shared tile '{}' shape {multiples:?} not divisible by {:?}",
                            g.name,
                            g.ty(*var).name,
                            tf.tiling
                        ));
                    }
                }
            }
        }
    }

    if iterations >= MAX_FUEL {
        return Err(format!(
            "{}: layout inference exceeded fuel {MAX_FUEL}",
            g.name
        ));
    }

    // Verify every Reg value received a valid layout compatible with its shape.
    for (idx, ty) in g.values.iter().enumerate() {
        let v = TileVal(idx as u32);
        if ty.space == MemorySpace::Reg
            && let Some(layout) = reg_layouts.get(&v)
            && !layout.fits_shape(&ty.shape)
        {
            return Err(format!(
                "{}: register value '{}' shape {:?} incompatible with solved layout base {:?}",
                g.name,
                ty.name,
                ty.shape,
                layout.base_shape()
            ));
        }
    }

    Ok(LayoutSolution {
        reg_layouts,
        shared_transforms,
        relayout_edges,
        shared_plan,
        iterations,
    })
}

/// Construct a composable, register-resident FlashAttention forward
/// [`TileGraph`] (`Q @ K^T -> reduce_rows(max) -> online softmax -> cast -> P @
/// V`).
///
/// Works identically for Apple Metal 4 (direct `device` operands + register
/// `cooperative_tensor` handoff) and NVIDIA Hopper/Blackwell (staged TMA +
/// ping-pong warp-group specialization + `setmaxregister`).
pub fn flash_graph(target: TileTarget, dtype: DType, head_dim: u32) -> TileGraph {
    let (bm, bn, stages) = match target {
        TileTarget::Metal4 { .. } => (32u32, 32u32, 1u32),
        TileTarget::HopperSm90 { .. } => (64u32, 64u32, 2u32),
        TileTarget::BlackwellSm100 { .. } => (128u32, 64u32, 2u32),
    };
    let mut g = TileGraph::new(
        "tile_flash_attn",
        GridPolicy::Tiled {
            x: Dim::Sym("seq_q"),
            y: Dim::Sym("heads"),
            z: Dim::Lit(1),
        },
    );
    let q_g = g.val("q_gmem", vec![bm, head_dim], dtype, MemorySpace::Global);
    let k_g = g.val("k_gmem", vec![bn, head_dim], dtype, MemorySpace::Global);
    let v_g = g.val("v_gmem", vec![bn, head_dim], dtype, MemorySpace::Global);
    let o_g = g.val("o_gmem", vec![bm, head_dim], dtype, MemorySpace::Global);

    let (q_op, k_op, v_op) = if target.direct_mma() {
        g.shared_tree = SharedNode::Seq(Vec::new());
        (q_g, k_g, v_g)
    } else {
        let q_s = g.val("q_smem", vec![bm, head_dim], dtype, MemorySpace::Shared);
        let k_s = g.val("k_smem", vec![bn, head_dim], dtype, MemorySpace::Shared);
        let v_s = g.val("v_smem", vec![bn, head_dim], dtype, MemorySpace::Shared);
        let b = dtype.bytes();
        g.shared_tree = SharedNode::Seq(vec![
            SharedNode::Buffer {
                name: "q_smem",
                bytes: bm * head_dim * b,
                align: 128,
            },
            SharedNode::Buffer {
                name: "k_smem",
                bytes: stages * bn * head_dim * b,
                align: 128,
            },
            SharedNode::Buffer {
                name: "v_smem",
                bytes: stages * bn * head_dim * b,
                align: 128,
            },
            SharedNode::Barrier {
                name: "kv_mbar",
                count: stages * 2 + 2,
            },
        ]);
        (q_s, k_s, v_s)
    };

    let s_reg = g.val("s_reg", vec![bm, bn], DType::F32, MemorySpace::Reg);
    let m_tile = g.val("m_tile", vec![bm], DType::F32, MemorySpace::Reg);
    let m_i = g.val("m_i", vec![bm], DType::F32, MemorySpace::Reg);
    let alpha = g.val("alpha", vec![bm], DType::F32, MemorySpace::Reg);
    let p_f32 = g.val("p_f32", vec![bm, bn], DType::F32, MemorySpace::Reg);
    let l_tile = g.val("l_tile", vec![bm], DType::F32, MemorySpace::Reg);
    let l_i = g.val("l_i", vec![bm], DType::F32, MemorySpace::Reg);
    let p_low = g.val("p_low", vec![bm, bn], dtype, MemorySpace::Reg);
    let o_acc = g.val("o_acc", vec![bm, head_dim], DType::F32, MemorySpace::Reg);
    let o_low = g.val("o_low", vec![bm, head_dim], dtype, MemorySpace::Reg);

    let compute_body = vec![
        TileOp::ProfileRegion {
            name: "qk_mma",
            body: vec![TileOp::Mma {
                dst: s_reg,
                lhs: q_op,
                rhs: k_op,
                acc: None,
                trans_a: false,
                trans_b: true,
                relax_fp: true,
            }],
        },
        TileOp::ProfileRegion {
            name: "online_softmax",
            body: vec![
                TileOp::Reduce {
                    dst: m_tile,
                    src: s_reg,
                    axis: 1,
                    op: ReduceOp::Max,
                },
                TileOp::Map {
                    dst: m_i,
                    inputs: vec![m_i, m_tile],
                    expr: Expr::max(Expr::buf(0), Expr::buf(1)),
                },
                TileOp::Map {
                    dst: alpha,
                    inputs: vec![m_i, m_tile],
                    expr: Expr::un(super::uop::UnOp::Exp, Expr::sub(Expr::buf(0), Expr::buf(1))),
                },
                TileOp::Map {
                    dst: p_f32,
                    inputs: vec![s_reg, m_i],
                    expr: Expr::un(super::uop::UnOp::Exp, Expr::sub(Expr::buf(0), Expr::buf(1))),
                },
                TileOp::Reduce {
                    dst: l_tile,
                    src: p_f32,
                    axis: 1,
                    op: ReduceOp::Sum,
                },
                TileOp::Map {
                    dst: l_i,
                    inputs: vec![l_i, alpha, l_tile],
                    expr: Expr::fma(Expr::buf(0), Expr::buf(1), Expr::buf(2)),
                },
                TileOp::Map {
                    dst: o_acc,
                    inputs: vec![o_acc, alpha],
                    expr: Expr::mul(Expr::buf(0), Expr::buf(1)),
                },
                TileOp::Cast {
                    dst: p_low,
                    src: p_f32,
                    to: dtype,
                },
            ],
        },
        TileOp::ProfileRegion {
            name: "pv_mma",
            body: vec![TileOp::Mma {
                dst: o_acc,
                lhs: p_low,
                rhs: v_op,
                acc: Some(o_acc),
                trans_a: false,
                trans_b: false,
                relax_fp: true,
            }],
        },
    ];

    let roles = if target.direct_mma() {
        vec![(TileRole::Unified, compute_body)]
    } else {
        vec![
            (
                TileRole::Transfer {
                    groups: 1,
                    max_regs: 40,
                },
                vec![
                    TileOp::AsyncCopy {
                        src: k_g,
                        dst: k_op,
                        barrier: Some("kv_mbar"),
                        collective: false,
                    },
                    TileOp::AsyncCopy {
                        src: v_g,
                        dst: v_op,
                        barrier: Some("kv_mbar"),
                        collective: false,
                    },
                ],
            ),
            (
                TileRole::Compute {
                    groups: 2,
                    max_regs: 232,
                },
                compute_body,
            ),
        ]
    };

    if !target.direct_mma() {
        g.ops.push(TileOp::AsyncCopy {
            src: q_g,
            dst: q_op,
            barrier: Some("kv_mbar"),
            collective: false,
        });
    }
    g.ops.push(TileOp::StageLoop {
        label: "kv_loop",
        trip_dim: Dim::Sym("seq_kv"),
        step: bn,
        stages,
        acc_slots: 1,
        ping_pong: !target.direct_mma(),
        roles,
    });
    g.ops.push(TileOp::Map {
        dst: o_acc,
        inputs: vec![o_acc, l_i],
        expr: Expr::div(Expr::buf(0), Expr::buf(1)),
    });
    g.ops.push(TileOp::Cast {
        dst: o_low,
        src: o_acc,
        to: dtype,
    });
    g.ops.push(TileOp::AsyncCopy {
        src: o_low,
        dst: o_g,
        barrier: None,
        collective: false,
    });
    g
}

/// Construct a fused on-chip Newton-Schulz Polar Express [`TileGraph`]
/// (`A = X^T X`, `B = b A + c A^2`, `X = a X + X B`) executing multiple
/// iterations in registers / shared memory without global memory round-trips.
/// Lower a `Pattern::Map` [`KernelSpec`] to a [`TileGraph`] (BlockSpec
/// bridge): one `Global` value per buffer (concrete shapes resolved from
/// `env`, which must follow `spec.dims` order for `Dim::Var`), one
/// [`TileOp::Map`] per store with footprint inputs.
pub fn map_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::Map { rows, cols, stores } = &spec.pattern else {
        return Err(format!("{}: map_graph requires Pattern::Map", spec.name));
    };
    let mut g = TileGraph::new(
        spec.name,
        GridPolicy::Tiled {
            x: *rows,
            y: *cols,
            z: Dim::Lit(1),
        },
    );
    for b in &spec.bufs {
        let shape = match b.shape {
            Shape::Scalar => Vec::new(),
            Shape::Vec(d) => vec![d.resolve_in(&spec.dims, env)?],
            Shape::Mat(a, c) => vec![
                a.resolve_in(&spec.dims, env)?,
                c.resolve_in(&spec.dims, env)?,
            ],
            Shape::BatchedMat(a, c, d) => {
                vec![
                    a.resolve_in(&spec.dims, env)?,
                    c.resolve_in(&spec.dims, env)?,
                    d.resolve_in(&spec.dims, env)?,
                ]
            }
        };
        g.val(b.name, shape, b.dtype, MemorySpace::Global);
    }
    for (dst, e) in stores {
        let mut reads = Vec::new();
        super::uop::expr_bufs(e, &mut reads);
        reads.sort_unstable();
        reads.dedup();
        g.ops.push(TileOp::Map {
            dst: TileVal(*dst as u32),
            inputs: reads.iter().map(|&i| TileVal(i as u32)).collect(),
            expr: e.clone(),
        });
    }
    Ok(g)
}

pub fn polar_graph(target: TileTarget, tile: u32, iters: u32, dtype: DType) -> TileGraph {
    let mut g = TileGraph::new(
        "tile_polar_express",
        GridPolicy::Persistent {
            sm_count: match target {
                TileTarget::BlackwellSm100 { .. } => 148,
                TileTarget::HopperSm90 { .. } => 132,
                TileTarget::Metal4 { .. } => 10,
            },
            m_dim: Dim::Sym("m"),
            n_dim: Dim::Sym("n"),
            group_m: 2,
            cluster_x: match target {
                TileTarget::BlackwellSm100 {
                    collective: true, ..
                } => 2,
                _ => 1,
            },
        },
    );
    let x_g = g.val("x_gmem", vec![tile, tile], dtype, MemorySpace::Global);
    let x_reg = g.val("x_reg", vec![tile, tile], dtype, MemorySpace::Reg);
    let a_f32 = g.val("a_f32", vec![tile, tile], DType::F32, MemorySpace::Reg);
    let a_low = g.val("a_low", vec![tile, tile], dtype, MemorySpace::Reg);
    let a2_f32 = g.val("a2_f32", vec![tile, tile], DType::F32, MemorySpace::Reg);
    let b_f32 = g.val("b_f32", vec![tile, tile], DType::F32, MemorySpace::Reg);
    let b_low = g.val("b_low", vec![tile, tile], dtype, MemorySpace::Reg);
    let x_next = g.val("x_next", vec![tile, tile], DType::F32, MemorySpace::Reg);

    let b = dtype.bytes();
    g.shared_tree = SharedNode::Union(vec![
        SharedNode::Buffer {
            name: "x_stage",
            bytes: tile * tile * b,
            align: 128,
        },
        SharedNode::Buffer {
            name: "epilogue_stage",
            bytes: tile * tile * b,
            align: 128,
        },
    ]);

    g.ops.push(TileOp::AsyncCopy {
        src: x_g,
        dst: x_reg,
        barrier: None,
        collective: false,
    });
    let iter_body = vec![
        // A = X^T X
        TileOp::Mma {
            dst: a_f32,
            lhs: x_reg,
            rhs: x_reg,
            acc: None,
            trans_a: true,
            trans_b: false,
            relax_fp: true,
        },
        TileOp::Cast {
            dst: a_low,
            src: a_f32,
            to: dtype,
        },
        // A^2 = A @ A
        TileOp::Mma {
            dst: a2_f32,
            lhs: a_low,
            rhs: a_low,
            acc: None,
            trans_a: false,
            trans_b: false,
            relax_fp: true,
        },
        // B = b * A + c * A^2
        TileOp::Map {
            dst: b_f32,
            inputs: vec![a_f32, a2_f32],
            expr: Expr::fma(
                Expr::param(1),
                Expr::buf(0),
                Expr::mul(Expr::param(2), Expr::buf(1)),
            ),
        },
        TileOp::Cast {
            dst: b_low,
            src: b_f32,
            to: dtype,
        },
        // X_next = a * X + X @ B
        TileOp::Mma {
            dst: x_next,
            lhs: x_reg,
            rhs: b_low,
            acc: None,
            trans_a: false,
            trans_b: false,
            relax_fp: true,
        },
        TileOp::Map {
            dst: x_next,
            inputs: vec![x_reg, x_next],
            expr: Expr::fma(Expr::param(0), Expr::buf(0), Expr::buf(1)),
        },
        TileOp::Cast {
            dst: x_reg,
            src: x_next,
            to: dtype,
        },
    ];
    g.ops.push(TileOp::StageLoop {
        label: "polar_iters",
        trip_dim: Dim::Lit(iters),
        step: 1,
        stages: 1,
        acc_slots: 1,
        ping_pong: false,
        roles: vec![(TileRole::Unified, iter_body)],
    });
    g.ops.push(TileOp::AsyncCopy {
        src: x_reg,
        dst: x_g,
        barrier: None,
        collective: false,
    });
    g
}

/// Construct an overlapped multi-GPU collective matrix multiplication
/// [`TileGraph`] using `GridPolicy::Dynamic` (`planar_snake` traversal),
/// `MemorySpace::Remote`, `TileOp::RemoteSend` (`delay_release = 1`), and
/// `SharedNode::Union` lifetime overlay between staging and epilogue.
pub fn collective_graph(
    target: TileTarget,
    dtype: DType,
    bm: u32,
    bn: u32,
    bk: u32,
    stages: u32,
) -> TileGraph {
    let stages = stages.max(2);
    let cluster_x = match target {
        TileTarget::BlackwellSm100 {
            collective: true, ..
        } => 2,
        _ => 1,
    };
    let mut g = TileGraph::new(
        "tile_collective_gemm",
        GridPolicy::Dynamic {
            m_dim: Dim::Sym("m"),
            n_dim: Dim::Sym("n"),
            minor_m: false,
            snake_w: 4,
            cluster_x,
        },
    );
    let a_g = g.val("a_gmem", vec![bm, bk], dtype, MemorySpace::Global);
    let b_g = g.val("b_gmem", vec![bk, bn], dtype, MemorySpace::Global);
    let c_g = g.val("c_gmem", vec![bm, bn], dtype, MemorySpace::Global);
    let peer_r = g.val("a_remote", vec![bm, bk], dtype, MemorySpace::Remote);
    let acc = g.val("c_acc", vec![bm, bn], DType::F32, MemorySpace::Reg);
    let out_low = g.val("c_low", vec![bm, bn], dtype, MemorySpace::Reg);

    let (a_op, b_op) = if target.direct_mma() {
        g.shared_tree = SharedNode::Seq(Vec::new());
        (a_g, b_g)
    } else {
        let a_s = g.val("a_smem", vec![bm, bk], dtype, MemorySpace::Shared);
        let b_s = g.val("b_smem", vec![bk, bn], dtype, MemorySpace::Shared);
        let b = dtype.bytes();
        g.shared_tree = SharedNode::Seq(vec![
            SharedNode::Union(vec![
                SharedNode::Seq(vec![
                    SharedNode::Buffer {
                        name: "a_smem",
                        bytes: stages * bm * bk * b,
                        align: 128,
                    },
                    SharedNode::Buffer {
                        name: "b_smem",
                        bytes: stages * bk * bn * b,
                        align: 128,
                    },
                ]),
                SharedNode::Buffer {
                    name: "epi_smem",
                    bytes: bm * bn * b,
                    align: 128,
                },
            ]),
            SharedNode::Barrier {
                name: "ring_mbar",
                count: stages * 2 + 2,
            },
        ]);
        (a_s, b_s)
    };

    let mma_op = TileOp::Mma {
        dst: acc,
        lhs: a_op,
        rhs: b_op,
        acc: Some(acc),
        trans_a: false,
        trans_b: false,
        relax_fp: true,
    };
    let send_op = TileOp::RemoteSend {
        src: a_op,
        dst: peer_r,
        peer_axis: "tp",
        delay_release: 1,
    };
    let is_bw = matches!(target, TileTarget::BlackwellSm100 { .. });
    let roles = if target.direct_mma() {
        vec![(TileRole::Unified, vec![mma_op, send_op])]
    } else if is_bw {
        vec![(
            TileRole::Compute {
                groups: 2,
                max_regs: 232,
            },
            vec![TileOp::WarpMap(vec![
                (
                    WarpRole::Tma,
                    vec![
                        TileOp::AsyncCopy {
                            src: a_g,
                            dst: a_op,
                            barrier: Some("ring_mbar"),
                            collective: cluster_x > 1,
                        },
                        TileOp::AsyncCopy {
                            src: b_g,
                            dst: b_op,
                            barrier: Some("ring_mbar"),
                            collective: cluster_x > 1,
                        },
                        send_op,
                    ],
                ),
                (WarpRole::Mma, vec![mma_op]),
            ])],
        )]
    } else {
        vec![
            (
                TileRole::Transfer {
                    groups: 1,
                    max_regs: 40,
                },
                vec![
                    TileOp::AsyncCopy {
                        src: a_g,
                        dst: a_op,
                        barrier: Some("ring_mbar"),
                        collective: cluster_x > 1,
                    },
                    TileOp::AsyncCopy {
                        src: b_g,
                        dst: b_op,
                        barrier: Some("ring_mbar"),
                        collective: cluster_x > 1,
                    },
                    send_op,
                ],
            ),
            (
                TileRole::Compute {
                    groups: 2,
                    max_regs: 232,
                },
                vec![mma_op],
            ),
        ]
    };

    g.ops.push(TileOp::StageLoop {
        label: "ring_k",
        trip_dim: Dim::Sym("k"),
        step: bk,
        stages,
        acc_slots: if is_bw { 2 } else { 1 },
        ping_pong: !target.direct_mma(),
        roles,
    });
    g.ops.push(TileOp::Cast {
        dst: out_low,
        src: acc,
        to: dtype,
    });
    g.ops.push(TileOp::AsyncCopy {
        src: out_low,
        dst: c_g,
        barrier: None,
        collective: false,
    });
    g
}

/// Compile-time microsecond autotuner legality gate verifying tile
/// divisibility, epilogue tiling, cluster legality, register budget, and
/// `SharedPlan` SRAM capacity before invoking Metal or CUDA compilation.
pub fn check_sched(
    sc: TileSchedule,
    target: TileTarget,
    dtype: DType,
    is_attn: bool,
) -> Result<u32, String> {
    if sc.bm < 16 || sc.bn < 16 {
        return Err(format!("tile {}x{} below 16x16 minimum", sc.bm, sc.bn));
    }
    if sc.threads < 32 || !sc.threads.is_multiple_of(32) {
        return Err(format!("threads {} must be a multiple of 32", sc.threads));
    }
    if sc.epi_m > 0 && !sc.bm.is_multiple_of(sc.epi_m) {
        return Err(format!("epi_m {} does not divide bm {}", sc.epi_m, sc.bm));
    }
    if sc.epi_n > 0 && !sc.bn.is_multiple_of(sc.epi_n) {
        return Err(format!("epi_n {} does not divide bn {}", sc.epi_n, sc.bn));
    }
    if is_attn && (sc.bwd_bm < 16 || sc.bwd_bn < 16) {
        return Err(format!(
            "backward attention tile {}x{} below 16x16",
            sc.bwd_bm, sc.bwd_bn
        ));
    }
    let stages = sc.stages.max(1);
    let eb = dtype.bytes().max(1);

    match target {
        TileTarget::Metal4 { sram_bytes, .. } => {
            if sc.collective > 1 {
                return Err(String::from("Metal 4 does not support CTA clusters"));
            }
            if sc.dynamic_grid {
                return Err(String::from("Metal 4 does not support CUDA dynamic grid"));
            }
            if !is_attn && sc.use_tensorops {
                return Ok(0);
            }
            let tree = if is_attn && sc.use_tensorops {
                SharedNode::Seq(vec![
                    SharedNode::Buffer {
                        name: "s_tg",
                        bytes: sc.bm * sc.bn * 4,
                        align: 16,
                    },
                    SharedNode::Buffer {
                        name: "p_tg",
                        bytes: sc.bm * sc.bn * eb,
                        align: 16,
                    },
                    SharedNode::Buffer {
                        name: "o_tg",
                        bytes: sc.bm * 64 * 4,
                        align: 16,
                    },
                    SharedNode::Buffer {
                        name: "meta_tg",
                        bytes: sc.bm * 16,
                        align: 16,
                    },
                ])
            } else if is_attn {
                SharedNode::Buffer {
                    name: "attn_sm",
                    bytes: sc.threads * 4,
                    align: 16,
                }
            } else {
                let bk = sc.bk.max(16);
                let pad = sc.smem_pad.max(4).next_multiple_of(4);
                let sg = (sc.threads / 32).max(1);
                let stage_eb = sc.stage_dtype.bytes().max(1);
                let elems = (sc.bm * (bk + pad) + bk * (sc.bn + pad)).max(sg * 64);
                SharedNode::Buffer {
                    name: "simd_sm",
                    bytes: elems * stage_eb * stages,
                    align: 16,
                }
            };
            Ok(SharedPlan::compile(&tree, sram_bytes)?.total_bytes)
        }
        TileTarget::HopperSm90 { sram_bytes } | TileTarget::BlackwellSm100 { sram_bytes, .. } => {
            let is_bw = matches!(target, TileTarget::BlackwellSm100 { .. });
            if sc.collective > 2 {
                return Err(format!("collective {} exceeds 2-CTA limit", sc.collective));
            }
            if sc.collective == 2 && !is_bw {
                return Err(String::from("2-CTA collective MMA requires Blackwell"));
            }
            if sc.collective == 2 && !is_attn && !sc.bm.is_multiple_of(64) {
                return Err(format!("2-CTA collective requires 64 | bm (got {})", sc.bm));
            }
            if sc.compute_regs > 0
                && (!(128..=256).contains(&sc.compute_regs) || !sc.compute_regs.is_multiple_of(8))
            {
                return Err(format!(
                    "compute_regs {} must be in 128..=256 and multiple of 8",
                    sc.compute_regs
                ));
            }
            let epi_m = if sc.epi_m > 0 { sc.epi_m } else { sc.bm };
            let epi_n = if sc.epi_n > 0 { sc.epi_n } else { sc.bn };
            let bk = sc.bk.max(16);
            let main_node = if is_attn {
                SharedNode::Seq(vec![
                    SharedNode::Buffer {
                        name: "q_smem",
                        bytes: sc.bm * 64 * eb,
                        align: 128,
                    },
                    SharedNode::Buffer {
                        name: "k_smem",
                        bytes: stages * sc.bn * 64 * eb,
                        align: 128,
                    },
                    SharedNode::Buffer {
                        name: "v_smem",
                        bytes: stages * sc.bn * 64 * eb,
                        align: 128,
                    },
                ])
            } else {
                let a_part = if sc.collective == 2 { sc.bm / 2 } else { sc.bm };
                SharedNode::Seq(vec![
                    SharedNode::Buffer {
                        name: "a_smem",
                        bytes: stages * a_part * bk * eb,
                        align: 128,
                    },
                    SharedNode::Buffer {
                        name: "b_smem",
                        bytes: stages * bk * sc.bn * eb,
                        align: 128,
                    },
                ])
            };
            let epi_node = SharedNode::Buffer {
                name: "epi_smem",
                bytes: epi_m * epi_n * eb,
                align: 128,
            };
            let tree = SharedNode::Seq(vec![
                SharedNode::Union(vec![main_node, epi_node]),
                SharedNode::Barrier {
                    name: "pipe_mbar",
                    count: stages * 2 + 2,
                },
            ]);
            Ok(SharedPlan::compile(&tree, sram_bytes)?.total_bytes)
        }
    }
}

fn tile_dt(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::Bf16 => "bf16",
        DType::Fp8E4M3 => "f8E4M3FN",
        DType::Fp8E5M2 => "f8E5M2",
        DType::Fp4E2M1 => "f4E2M1FN",
        DType::U32 | DType::I32 => "i32",
    }
}

fn type_str(ty: &TileType) -> String {
    let dims: Vec<String> = ty.shape.iter().map(|d| format!("{d}")).collect();
    format!("!cuda_tile.tile<{}x{}>", dims.join("x"), tile_dt(ty.dtype))
}

fn emit_ops(g: &TileGraph, ops: &[TileOp], indent: &str, out: &mut String) {
    for op in ops {
        match op {
            TileOp::AsyncCopy {
                src,
                dst,
                barrier,
                collective,
            } => {
                let s = g.ty(*src);
                let d = g.ty(*dst);
                if s.space == MemorySpace::Global {
                    out.push_str(&format!(
                        "{indent}%{}, %tok_{} = cuda_tile.load_view_tko weak %{}[%c0, %c0] {{allow_tma = true, collective = {collective}, barrier = \"{}\"}} : {} -> {}, !cuda_tile.token\n",
                        d.name,
                        dst.0,
                        s.name,
                        barrier.unwrap_or("none"),
                        type_str(s),
                        type_str(d),
                    ));
                } else {
                    out.push_str(&format!(
                        "{indent}%tok_{} = cuda_tile.store_view_tko weak %{}, %{}[%c0, %c0] {{allow_tma = true}} : {}, {} -> !cuda_tile.token\n",
                        dst.0,
                        s.name,
                        d.name,
                        type_str(s),
                        type_str(d),
                    ));
                }
            }
            TileOp::Mma {
                dst,
                lhs,
                rhs,
                acc,
                trans_a,
                trans_b,
                ..
            } => {
                let d = g.ty(*dst);
                let l = g.ty(*lhs);
                let r = g.ty(*rhs);
                let acc_s = acc.map_or_else(
                    || format!("%zero_{}", dst.0),
                    |a| format!("%{}", g.ty(a).name),
                );
                out.push_str(&format!(
                    "{indent}%{} = cuda_tile.mmaf %{}, %{}, {acc_s} {{trans_a = {trans_a}, trans_b = {trans_b}}} : {}, {}, {} -> {}\n",
                    d.name,
                    l.name,
                    r.name,
                    type_str(l),
                    type_str(r),
                    type_str(d),
                    type_str(d),
                ));
            }
            TileOp::Reduce { dst, src, axis, op } => {
                let d = g.ty(*dst);
                let s = g.ty(*src);
                let op_name = match op {
                    ReduceOp::Sum => "addf",
                    ReduceOp::Max => "maximumf",
                    ReduceOp::Min => "minimumf",
                };
                out.push_str(&format!(
                    "{indent}%{} = cuda_tile.reduce %{} dim={axis} identities=[0.0] {{op = \"{op_name}\"}} : {} -> {}\n",
                    d.name,
                    s.name,
                    type_str(s),
                    type_str(d),
                ));
            }
            TileOp::Map { dst, inputs, .. } => {
                let d = g.ty(*dst);
                let ins: Vec<String> = inputs
                    .iter()
                    .map(|v| format!("%{}", g.ty(*v).name))
                    .collect();
                out.push_str(&format!(
                    "{indent}%{} = cuda_tile.map ({}) : {}\n",
                    d.name,
                    ins.join(", "),
                    type_str(d),
                ));
            }
            TileOp::Cast { dst, src, to } => {
                let d = g.ty(*dst);
                let s = g.ty(*src);
                out.push_str(&format!(
                    "{indent}%{} = cuda_tile.ftof %{} : {} -> !cuda_tile.tile<{}>\n",
                    d.name,
                    s.name,
                    type_str(s),
                    tile_dt(*to),
                ));
            }
            TileOp::Relayout { dst, src } => {
                let d = g.ty(*dst);
                let s = g.ty(*src);
                out.push_str(&format!(
                    "{indent}%{} = cuda_tile.relayout %{} : {} -> {}\n",
                    d.name,
                    s.name,
                    type_str(s),
                    type_str(d),
                ));
            }
            TileOp::StageLoop {
                label,
                trip_dim,
                step,
                stages,
                acc_slots,
                ping_pong,
                roles,
            } => {
                out.push_str(&format!(
                    "{indent}cuda_tile.for %iv_{label} in (%c0 to %trip_{} step %c{step}) {{stages = {stages} : i32, acc_slots = {acc_slots} : i32, ping_pong = {ping_pong}}} {{\n",
                    match trip_dim {
                        Dim::Lit(n) => format!("{n}"),
                        Dim::Sym(s) => String::from(*s),
                        Dim::Var(i) => format!("var{i}"),
                    }
                ));
                let next_indent = format!("{indent}  ");
                for (role, body) in roles {
                    if !matches!(role, TileRole::Unified) {
                        out.push_str(&format!("{next_indent}// role={role:?}\n"));
                    }
                    emit_ops(g, body, &next_indent, out);
                }
                out.push_str(&format!("{indent}}}\n"));
            }
            TileOp::WarpMap(lanes) => {
                out.push_str(&format!("{indent}cuda_tile.warp_map {{\n"));
                let next_indent = format!("{indent}  ");
                for (role, body) in lanes {
                    out.push_str(&format!("{next_indent}// warp_role={role:?}\n"));
                    emit_ops(g, body, &next_indent, out);
                }
                out.push_str(&format!("{indent}}}\n"));
            }
            TileOp::RemoteSend {
                src,
                dst,
                peer_axis,
                delay_release,
            } => {
                let s = g.ty(*src);
                let d = g.ty(*dst);
                out.push_str(&format!(
                    "{indent}%tok_rem_{} = cuda_tile.remote_store_tko weak %{}, %{}[%c0, %c0] {{peer_axis = \"{peer_axis}\", delay_release = {delay_release} : i32}} : {}, {} -> !cuda_tile.token\n",
                    dst.0,
                    s.name,
                    d.name,
                    type_str(s),
                    type_str(d),
                ));
            }
            TileOp::ProfileRegion { name, body } => {
                out.push_str(&format!("{indent}cuda_tile.region \"{name}\" {{\n"));
                let next_indent = format!("{indent}  ");
                emit_ops(g, body, &next_indent, out);
                out.push_str(&format!("{indent}}}\n"));
            }
        }
    }
}

/// Lower a solved [`TileGraph`] into complete, structured `cuda_tile` MLIR
/// carrying verified SRAM footprint, persistent SM grid policy, and cluster
/// attributes.
pub fn emit_cuda(g: &TileGraph, target: TileTarget, sm: u32) -> Result<String, String> {
    let sol = solve_layouts(g, target)?;
    let (cga, grid_attr) = match g.grid {
        GridPolicy::Persistent {
            cluster_x, group_m, ..
        } => (
            cluster_x.max(1),
            format!(", persistent = true, group_m = {group_m}"),
        ),
        GridPolicy::Dynamic {
            cluster_x,
            minor_m,
            snake_w,
            ..
        } => (
            cluster_x.max(1),
            format!(", dynamic_sched = true, minor_m = {minor_m}, snake_w = {snake_w}"),
        ),
        GridPolicy::Tiled { .. } => (1, String::new()),
    };
    let mut args = Vec::new();
    for ty in &g.values {
        if matches!(ty.space, MemorySpace::Global | MemorySpace::Remote) {
            args.push(format!(
                "%{}: !cuda_tile.ptr<{}>",
                ty.name,
                tile_dt(ty.dtype)
            ));
        }
    }
    let mut out = format!(
        "cuda_tile.module @{} attributes {{sram_bytes = {} : i32, layout_iters = {} : i32}} {{\n\
         \x20 cuda_tile.entry @{}({}) attributes {{optimization_hints = <sm_{sm} = {{num_cta_in_cga = {cga}, max_divisibility = 16{grid_attr}}}>}} {{\n\
         \x20   %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n",
        g.name,
        sol.shared_plan.total_bytes,
        sol.iterations,
        g.name,
        args.join(", "),
    );
    emit_ops(g, &g.ops, "    ", &mut out);
    out.push_str("    cuda_tile.return\n  }\n}\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::layout::LayoutExpr;
    use super::*;

    #[test]
    fn flash_targets() {
        for target in [
            TileTarget::metal_apple(),
            TileTarget::hopper(),
            TileTarget::blackwell(true),
        ] {
            let g = flash_graph(target, DType::Bf16, 64);
            let sol = solve_layouts(&g, target).unwrap();
            assert!(sol.relayout_edges.is_empty());
            assert!(sol.shared_plan.total_bytes <= target.sram_limit());
            assert!(sol.iterations >= 1);
            // Metal 4 direct global MMA requires zero shared staging bytes.
            if matches!(target, TileTarget::Metal4 { .. }) {
                assert_eq!(sol.shared_plan.total_bytes, 0);
            } else {
                assert!(sol.shared_plan.total_bytes > 0);
            }
        }
    }

    #[test]
    fn polar_emit() {
        let g_m4 = polar_graph(TileTarget::metal_apple(), 32, 5, DType::Bf16);
        let sol_m4 = solve_layouts(&g_m4, TileTarget::metal_apple()).unwrap();
        // Union overlays x_stage and epilogue_stage at offset 0.
        assert_eq!(sol_m4.shared_plan.offset("x_stage"), Some(0));
        assert_eq!(sol_m4.shared_plan.offset("epilogue_stage"), Some(0));
        assert_eq!(sol_m4.shared_plan.total_bytes, 32 * 32 * 2);

        let g_b200 = polar_graph(TileTarget::blackwell(true), 128, 5, DType::Bf16);
        let mlir = emit_cuda(&g_b200, TileTarget::blackwell(true), 100).unwrap();
        assert!(mlir.contains("cuda_tile.mmaf"));
        assert!(mlir.contains("cuda_tile.for %iv_polar_iters"));
        assert!(mlir.contains("num_cta_in_cga = 2"));
    }

    #[test]
    fn map_bridge() {
        let spec = crate::semantics::ir::ops::axpby();
        let g = map_graph(&spec, &[("m", 4), ("n", 3)]).unwrap();
        assert_eq!(g.values.len(), 3);
        assert_eq!(g.ty(TileVal(0)).shape, vec![4, 3]);
        assert_eq!(g.ops.len(), 1);
        let sol = solve_layouts(&g, TileTarget::hopper()).unwrap();
        assert_eq!(sol.shared_plan.total_bytes, 0);
        let mlir = emit_cuda(&g, TileTarget::hopper(), 90).unwrap();
        assert!(mlir.contains("axpby"), "{mlir}");
        let gemm = crate::semantics::ir::ops::bgemm(false, false, false, TileSchedule::default());
        assert!(map_graph(&gemm, &[("batch", 1), ("m", 4), ("n", 4), ("k", 4)]).is_err());
    }

    #[test]
    fn bad_divides() {
        let target = TileTarget::hopper();
        let mut g = TileGraph::new(
            "bad_div",
            GridPolicy::Tiled {
                x: Dim::Lit(1),
                y: Dim::Lit(1),
                z: Dim::Lit(1),
            },
        );
        let a_g = g.val("a_g", vec![64, 50], DType::Bf16, MemorySpace::Global);
        let a_s = g.val("a_s", vec![64, 50], DType::Bf16, MemorySpace::Shared);
        g.ops.push(TileOp::AsyncCopy {
            src: a_g,
            dst: a_s,
            barrier: None,
            collective: false,
        });
        let err = solve_layouts(&g, target).unwrap_err();
        assert!(err.contains("not divisible"));
    }

    #[test]
    fn collective_pipeline() {
        let bw = TileTarget::blackwell(true);
        let cg = collective_graph(bw, DType::Bf16, 128, 128, 64, 4);
        let mlir = emit_cuda(&cg, bw, 100).unwrap();
        assert!(mlir.contains("remote_store_tko"));
        assert!(mlir.contains("dynamic_sched = true"));
        assert!(mlir.contains("num_cta_in_cga = 2"));
        assert!(mlir.contains("cuda_tile.warp_map"));
        assert!(mlir.contains("acc_slots = 2"));

        // Symbolic LayoutExpr algebra and transferability predicate.
        let mut env = BTreeMap::new();
        env.insert(0, TiledLayout::metal_tile());
        let red_expr = LayoutExpr::Reduce {
            src: alloc::boxed::Box::new(LayoutExpr::Var(0)),
            axis: 1,
        };
        assert_eq!(red_expr.eval(&env).unwrap(), Some(TiledLayout::metal_row()));
        assert!(TiledLayout::metal_tile().is_transferable(&TiledLayout::metal_tile()));
        assert!(!TiledLayout::metal_tile().is_transferable(&TiledLayout::wgmma()));

        // BufferedRef classifies invariant Q as Hoisted, Metal 4 global as
        // DirectGlobal, and Blackwell K/V as RingStaged with static in-bounds
        // proof.
        let q_spec = BlockSpec::new(vec![64, 64], vec![Some(0), None], MemorySpace::Global);
        let k_spec = BlockSpec::new(vec![64, 64], vec![Some(1), None], MemorySpace::Global);
        let q_ref = BufferedRef::classify(TileVal(0), q_spec, 1, &[4096, 64], 3, bw);
        assert_eq!(q_ref.mode, BufferMode::Hoisted);
        let k_bw = BufferedRef::classify(TileVal(1), k_spec.clone(), 1, &[4096, 64], 3, bw);
        assert_eq!(
            k_bw.mode,
            BufferMode::RingStaged {
                slots: 3,
                in_bounds: true
            }
        );
        let k_m4 = BufferedRef::classify(
            TileVal(1),
            k_spec,
            1,
            &[4096, 64],
            3,
            TileTarget::metal_apple(),
        );
        assert_eq!(k_m4.mode, BufferMode::DirectGlobal);

        // Compile-time check_sched gate accepts legal schedules and prunes SRAM
        // overflow.
        let ok_m4 = TileSchedule::metal4_tops(32, 32, 4, false);
        assert!(check_sched(ok_m4, TileTarget::metal_apple(), DType::Bf16, true).is_ok());
        let big_attn_m4 = TileSchedule::metal4_tops(64, 64, 8, false);
        assert!(check_sched(big_attn_m4, TileTarget::metal_apple(), DType::Bf16, true).is_err());
        let mut bad_epi = TileSchedule::default();
        bad_epi.bm = 64;
        bad_epi.epi_m = 48;
        assert!(check_sched(bad_epi, bw, DType::Bf16, false).is_err());
    }
}
