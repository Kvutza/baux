//! Algebraic layout constraint generation and fuel-bounded constraint
//! propagation solver for [`TileGraph`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::layout::{MemorySpace, SharedPlan, SharedTransform, TiledLayout};
use super::graph::{TileGraph, TileOp, TileType, TileVal};
use super::liveness::reg_report;
use super::target::TileTarget;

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
    pub peak_regs: u32,
    pub iterations: u32,
}

struct SolveState {
    reg: BTreeMap<TileVal, TiledLayout>,
    shared: BTreeMap<TileVal, SharedTransform>,
    relayout: Vec<(TileVal, TileVal)>,
}

fn pin_shared(v: TileVal, ty: &TileType, target: TileTarget, out: &mut Vec<Constraint>) {
    let tf = target.shared_tf(ty.dtype);
    out.push(Constraint::PinShared(v, tf));
    out.push(Constraint::Divides {
        var: v,
        multiples: ty.shape.clone(),
    });
}

fn copy_rules(
    g: &TileGraph,
    src: TileVal,
    dst: TileVal,
    target: TileTarget,
    out: &mut Vec<Constraint>,
) {
    let s_ty = g.ty(src);
    let d_ty = g.ty(dst);
    if d_ty.space == MemorySpace::Shared {
        pin_shared(dst, d_ty, target, out);
    } else if s_ty.space == MemorySpace::Shared {
        pin_shared(src, s_ty, target, out);
    }
}

fn mma_operand(
    g: &TileGraph,
    in_v: TileVal,
    target: TileTarget,
    mma_layout: &TiledLayout,
    out: &mut Vec<Constraint>,
) -> Result<(), String> {
    let ity = g.ty(in_v);
    match ity.space {
        MemorySpace::Reg => {
            out.push(Constraint::PinReg(in_v, mma_layout.clone()));
            Ok(())
        }
        MemorySpace::Shared => {
            pin_shared(in_v, ity, target, out);
            Ok(())
        }
        MemorySpace::Global if !target.direct_mma() => Err(format!(
            "{}: target {:?} requires Shared/Reg staging for MMA operand '{}'",
            g.name, target, ity.name
        )),
        _ => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
fn mma_rules(
    g: &TileGraph,
    dst: TileVal,
    lhs: TileVal,
    rhs: TileVal,
    acc: Option<TileVal>,
    target: TileTarget,
    mma_layout: &TiledLayout,
    out: &mut Vec<Constraint>,
) -> Result<(), String> {
    let d_ty = g.ty(dst);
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
        out.push(Constraint::PinReg(dst, mma_layout.clone()));
    }
    if let Some(a) = acc
        && g.ty(a).space == MemorySpace::Reg
        && d_ty.space == MemorySpace::Reg
    {
        out.push(Constraint::EqualsReg(a, dst));
    }
    mma_operand(g, lhs, target, mma_layout, out)?;
    mma_operand(g, rhs, target, mma_layout, out)
}

fn reduce_rules(
    g: &TileGraph,
    dst: TileVal,
    src: TileVal,
    axis: usize,
    row_layout: &TiledLayout,
    out: &mut Vec<Constraint>,
) {
    out.push(Constraint::ReduceRel {
        large: src,
        small: dst,
        axis,
    });
    if axis == 1 && g.ty(dst).space == MemorySpace::Reg {
        out.push(Constraint::PinReg(dst, row_layout.clone()));
    }
}

fn map_rules(
    g: &TileGraph,
    dst: TileVal,
    inputs: &[TileVal],
    row_layout: &TiledLayout,
    out: &mut Vec<Constraint>,
) {
    let d_ty = g.ty(dst);
    if d_ty.space != MemorySpace::Reg {
        return;
    }
    for &iv in inputs {
        let ity = g.ty(iv);
        if ity.space != MemorySpace::Reg {
            continue;
        }
        if ity.shape == d_ty.shape {
            out.push(Constraint::EqualsReg(iv, dst));
        } else if ity.shape.len() == 1 && d_ty.shape.len() == 2 && ity.shape[0] == d_ty.shape[0] {
            // Row-broadcast operand (e.g. online softmax m_i / alpha).
            out.push(Constraint::PinReg(iv, row_layout.clone()));
        }
    }
}

fn remote_rules(
    g: &TileGraph,
    src: TileVal,
    dst: TileVal,
    target: TileTarget,
    out: &mut Vec<Constraint>,
) -> Result<(), String> {
    let s_ty = g.ty(src);
    let d_ty = g.ty(dst);
    if d_ty.space != MemorySpace::Remote {
        return Err(format!(
            "{}: RemoteSend dst '{}' must reside in MemorySpace::Remote",
            g.name, d_ty.name
        ));
    }
    if s_ty.space == MemorySpace::Shared {
        pin_shared(src, s_ty, target, out);
    }
    Ok(())
}

fn collect_rules(
    g: &TileGraph,
    ops: &[TileOp],
    target: TileTarget,
    out: &mut Vec<Constraint>,
) -> Result<(), String> {
    let mma_layout = target.mma_layout();
    let row_layout = target.row_layout();
    for op in ops {
        match op {
            TileOp::AsyncCopy { src, dst, .. } => copy_rules(g, *src, *dst, target, out),
            TileOp::Mma {
                dst, lhs, rhs, acc, ..
            } => mma_rules(g, *dst, *lhs, *rhs, *acc, target, &mma_layout, out)?,
            TileOp::Reduce { dst, src, axis, .. } => {
                reduce_rules(g, *dst, *src, *axis, &row_layout, out);
            }
            TileOp::Map { dst, inputs, .. } => map_rules(g, *dst, inputs, &row_layout, out),
            TileOp::Cast { dst, src, .. } => {
                if g.ty(*src).space == MemorySpace::Reg && g.ty(*dst).space == MemorySpace::Reg {
                    out.push(Constraint::EqualsReg(*src, *dst));
                }
            }
            TileOp::Relayout { dst, src } => out.push(Constraint::Relayout {
                src: *src,
                dst: *dst,
            }),
            TileOp::Gather {
                dst, src, index, ..
            } => {
                if g.ty(*src).space == MemorySpace::Reg && g.ty(*dst).space == MemorySpace::Reg {
                    out.push(Constraint::EqualsReg(*src, *dst));
                }
                let _ = index;
            }
            TileOp::Select {
                val_dst,
                idx_dst,
                src,
                ..
            } => {
                if g.ty(*src).space == MemorySpace::Reg && g.ty(*val_dst).space == MemorySpace::Reg
                {
                    out.push(Constraint::EqualsReg(*src, *val_dst));
                }
                if g.ty(*val_dst).space == MemorySpace::Reg
                    && g.ty(*idx_dst).space == MemorySpace::Reg
                {
                    out.push(Constraint::EqualsReg(*val_dst, *idx_dst));
                }
            }
            TileOp::RangeLoop { roles, .. } | TileOp::StageLoop { roles, .. } => {
                for (_, body) in roles {
                    collect_rules(g, body, target, out)?;
                }
            }
            TileOp::WarpMap(lanes) => {
                for (_, body) in lanes {
                    collect_rules(g, body, target, out)?;
                }
            }
            TileOp::RemoteSend { src, dst, .. } => remote_rules(g, *src, *dst, target, out)?,
            TileOp::ProfileRegion { body, .. } => collect_rules(g, body, target, out)?,
        }
    }
    Ok(())
}

fn pin_reg(
    g: &TileGraph,
    v: TileVal,
    layout: &TiledLayout,
    state: &mut SolveState,
) -> Result<bool, String> {
    if let Some(prev) = state.reg.get(&v) {
        if prev != layout {
            return Err(format!(
                "{}: conflicting register layouts for '{}': {prev:?} vs {layout:?}",
                g.name,
                g.ty(v).name
            ));
        }
        return Ok(false);
    }
    state.reg.insert(v, layout.clone());
    Ok(true)
}

fn pin_sh(
    g: &TileGraph,
    v: TileVal,
    tf: &SharedTransform,
    state: &mut SolveState,
) -> Result<bool, String> {
    if let Some(prev) = state.shared.get(&v) {
        if prev != tf {
            return Err(format!(
                "{}: conflicting shared transforms for '{}': {prev:?} vs {tf:?}",
                g.name,
                g.ty(v).name
            ));
        }
        return Ok(false);
    }
    state.shared.insert(v, tf.clone());
    Ok(true)
}

fn eq_reg(g: &TileGraph, a: TileVal, b: TileVal, state: &mut SolveState) -> Result<bool, String> {
    match (state.reg.get(&a).cloned(), state.reg.get(&b).cloned()) {
        (Some(la), None) => {
            state.reg.insert(b, la);
            Ok(true)
        }
        (None, Some(lb)) => {
            state.reg.insert(a, lb);
            Ok(true)
        }
        (Some(la), Some(lb)) if la != lb => Err(format!(
            "{}: incompatible register layouts between '{}' and '{}'",
            g.name,
            g.ty(a).name,
            g.ty(b).name
        )),
        _ => Ok(false),
    }
}

fn apply_reduce(
    g: &TileGraph,
    target: TileTarget,
    large: TileVal,
    small: TileVal,
    state: &mut SolveState,
) -> bool {
    let mut changed = false;
    if !state.reg.contains_key(&large) && g.ty(large).space == MemorySpace::Reg {
        state.reg.insert(large, target.mma_layout());
        changed = true;
    }
    if !state.reg.contains_key(&small) && g.ty(small).space == MemorySpace::Reg {
        state.reg.insert(small, target.row_layout());
        changed = true;
    }
    changed
}

fn apply_rule(
    g: &TileGraph,
    target: TileTarget,
    c: &Constraint,
    state: &mut SolveState,
) -> Result<bool, String> {
    match c {
        Constraint::PinReg(v, layout) => pin_reg(g, *v, layout, state),
        Constraint::PinShared(v, tf) => pin_sh(g, *v, tf, state),
        Constraint::EqualsReg(a, b) => eq_reg(g, *a, *b, state),
        Constraint::ReduceRel { large, small, .. } => {
            Ok(apply_reduce(g, target, *large, *small, state))
        }
        Constraint::Relayout { src, dst } => {
            if let (Some(ls), Some(ld)) = (state.reg.get(src), state.reg.get(dst))
                && ls != ld
                && !state.relayout.contains(&(*src, *dst))
            {
                state.relayout.push((*src, *dst));
            }
            Ok(false)
        }
        Constraint::Divides { var, multiples } => {
            if let Some(tf) = state.shared.get(var)
                && !tf.divides(multiples)
            {
                return Err(format!(
                    "{}: shared tile '{}' shape {multiples:?} not divisible by {:?}",
                    g.name,
                    g.ty(*var).name,
                    tf.tiling
                ));
            }
            Ok(false)
        }
    }
}

fn verify_regs(g: &TileGraph, reg: &BTreeMap<TileVal, TiledLayout>) -> Result<(), String> {
    for (idx, ty) in g.values.iter().enumerate() {
        let v = TileVal(idx as u32);
        if ty.space == MemorySpace::Reg
            && let Some(layout) = reg.get(&v)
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
    Ok(())
}

/// Fuel-bounded constraint solver assigning compatible register
/// [`TiledLayout`]s, shared-memory [`SharedTransform`]s, and verified
/// [`SharedPlan`] SRAM offsets.
pub fn solve_layouts(g: &TileGraph, target: TileTarget) -> Result<LayoutSolution, String> {
    const MAX_FUEL: u32 = 10_000;
    let shared_plan = SharedPlan::compile(&g.shared_tree, target.sram_limit())?;
    let mut constraints = Vec::new();
    collect_rules(g, &g.ops, target, &mut constraints)?;

    let mut state = SolveState {
        reg: BTreeMap::new(),
        shared: BTreeMap::new(),
        relayout: Vec::new(),
    };

    let mut iterations = 0u32;
    let mut changed = true;
    while changed && iterations < MAX_FUEL {
        changed = false;
        iterations += 1;
        for c in &constraints {
            if apply_rule(g, target, c, &mut state)? {
                changed = true;
            }
        }
    }

    if iterations >= MAX_FUEL {
        return Err(format!(
            "{}: layout inference exceeded fuel {MAX_FUEL}",
            g.name
        ));
    }

    verify_regs(g, &state.reg)?;
    let peak_regs = reg_report(g, target).peak_regs;
    Ok(LayoutSolution {
        reg_layouts: state.reg,
        shared_transforms: state.shared,
        relayout_edges: state.relayout,
        shared_plan,
        peak_regs,
        iterations,
    })
}
