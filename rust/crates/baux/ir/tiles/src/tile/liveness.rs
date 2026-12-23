//! Exact per-thread register liveness and spill-budget verification for
//! [`TileGraph`] across Metal 4 (96 GPRs) and CUDA (255 regs).

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::layout::MemorySpace;
use super::graph::{TileGraph, TileOp, TileVal};
use super::target::TileTarget;

/// Register-liveness summary over a [`TileGraph`] for a specific
/// [`TileTarget`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegReport {
    pub peak_regs: u32,
    pub max_regs: u32,
    pub peak_op: usize,
    pub spills: bool,
}

fn val_regs(g: &TileGraph, v: TileVal, threads: u32) -> u32 {
    let ty = g.ty(v);
    if ty.space != MemorySpace::Reg {
        return 0;
    }
    let bytes = ty.bytes();
    let per_thr = bytes.div_ceil(threads.max(1));
    per_thr.div_ceil(4)
}

fn op_io(op: &TileOp, defs: &mut Vec<TileVal>, uses: &mut Vec<TileVal>) {
    match op {
        TileOp::AsyncCopy { src, dst, .. }
        | TileOp::Reduce { src, dst, .. }
        | TileOp::Cast { src, dst, .. }
        | TileOp::Relayout { src, dst }
        | TileOp::RemoteSend { src, dst, .. } => {
            uses.push(*src);
            defs.push(*dst);
        }
        TileOp::Mma {
            dst, lhs, rhs, acc, ..
        } => {
            uses.push(*lhs);
            uses.push(*rhs);
            if let Some(a) = acc {
                uses.push(*a);
            }
            defs.push(*dst);
        }
        TileOp::Map { dst, inputs, .. } => {
            for &v in inputs {
                uses.push(v);
            }
            defs.push(*dst);
        }
        TileOp::Gather {
            dst, src, index, ..
        } => {
            uses.push(*src);
            uses.push(*index);
            defs.push(*dst);
        }
        TileOp::Select {
            val_dst,
            idx_dst,
            src,
            ..
        } => {
            uses.push(*src);
            defs.push(*val_dst);
            defs.push(*idx_dst);
        }
        TileOp::RangeLoop { bounds, roles, .. } => {
            uses.push(*bounds);
            for (_, body) in roles {
                for sub in body {
                    op_io(sub, defs, uses);
                }
            }
        }
        TileOp::StageLoop { roles, carried, .. } => {
            for (init, state) in carried {
                uses.push(*init);
                defs.push(*state);
            }
            for (_, body) in roles {
                for sub in body {
                    op_io(sub, defs, uses);
                }
            }
        }
        TileOp::WarpMap(roles) => {
            for (_, body) in roles {
                for sub in body {
                    op_io(sub, defs, uses);
                }
            }
        }
        TileOp::ProfileRegion { body, .. } => {
            for sub in body {
                op_io(sub, defs, uses);
            }
        }
    }
}

fn flatten_ops<'a>(
    ops: &'a [TileOp],
    out: &mut Vec<&'a TileOp>,
    loop_carried: &mut BTreeSet<TileVal>,
) {
    for op in ops {
        match op {
            TileOp::ProfileRegion { body, .. } => flatten_ops(body, out, loop_carried),
            TileOp::WarpMap(roles) => {
                for (_, body) in roles {
                    flatten_ops(body, out, loop_carried);
                }
            }
            TileOp::RangeLoop { roles, .. } => {
                let mut d = Vec::new();
                let mut u = Vec::new();
                for (_, body) in roles {
                    for sub in body {
                        op_io(sub, &mut d, &mut u);
                    }
                    flatten_ops(body, out, loop_carried);
                }
                let dset: BTreeSet<TileVal> = d.into_iter().collect();
                for v in u {
                    if dset.contains(&v) {
                        loop_carried.insert(v);
                    }
                }
            }
            TileOp::StageLoop { roles, carried, .. } => {
                for (_, state) in carried {
                    loop_carried.insert(*state);
                }
                let mut d = Vec::new();
                let mut u = Vec::new();
                for (_, body) in roles {
                    for sub in body {
                        op_io(sub, &mut d, &mut u);
                    }
                    flatten_ops(body, out, loop_carried);
                }
                // Any Reg value both read and written inside a StageLoop is
                // loop-carried and stays live across the entire loop body.
                let dset: BTreeSet<TileVal> = d.into_iter().collect();
                for v in u {
                    if dset.contains(&v) {
                        loop_carried.insert(v);
                    }
                }
            }
            leaf => out.push(leaf),
        }
    }
}

/// Compute exact per-thread peak live 32-bit register pressure over `g`.
pub fn reg_report(g: &TileGraph, target: TileTarget) -> RegReport {
    let threads = target.threads();
    let max_regs = target.max_regs();
    let mut flat = Vec::new();
    let mut carried = BTreeSet::new();
    flatten_ops(&g.ops, &mut flat, &mut carried);

    let mut io: Vec<(Vec<TileVal>, Vec<TileVal>)> = Vec::with_capacity(flat.len());
    let mut last_use: Vec<Option<usize>> = alloc::vec![None; g.values.len()];
    for (idx, op) in flat.iter().enumerate() {
        let mut d = Vec::new();
        let mut u = Vec::new();
        op_io(op, &mut d, &mut u);
        for &v in &u {
            last_use[v.0 as usize] = Some(idx);
        }
        io.push((d, u));
    }

    let mut live: BTreeSet<TileVal> = carried.clone();
    let mut peak_regs = 0u32;
    let mut peak_op = 0usize;
    // Account for scalar loop/addressing overhead (8 GPRs).
    let base_regs = 8u32;

    for (idx, (defs, uses)) in io.iter().enumerate() {
        for &d in defs {
            if g.ty(d).space == MemorySpace::Reg {
                live.insert(d);
            }
        }
        let cur: u32 = base_regs + live.iter().map(|&v| val_regs(g, v, threads)).sum::<u32>();
        if cur > peak_regs {
            peak_regs = cur;
            peak_op = idx;
        }
        for &u in uses {
            if !carried.contains(&u) && last_use[u.0 as usize] == Some(idx) {
                live.remove(&u);
            }
        }
    }

    RegReport {
        peak_regs,
        max_regs,
        peak_op,
        spills: peak_regs > max_regs,
    }
}

/// Hard compile-time register-spill gate (`peak_regs <= target.max_regs()`).
pub fn check_regs(g: &TileGraph, target: TileTarget) -> Result<RegReport, String> {
    let rep = reg_report(g, target);
    if rep.spills {
        return Err(format!(
            "{}: estimated {} regs/thread at op {} exceeds {:?} cap ({})",
            g.name, rep.peak_regs, rep.peak_op, target, rep.max_regs
        ));
    }
    Ok(rep)
}
