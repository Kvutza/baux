//! Target-independent [`TileGraph`] optimization pass run once before CPU,
//! Metal 4, and CUDA TileIR lowering.
//!
//! Combines:
//! - `[ZHS+26]` FlashAttention-4 conditional online-softmax rescaling (`tau =
//!   8.0`) and partial FMA `exp2` emulation (`10-25%` of row when SFU-bound
//!   with register headroom).
//! - Colfax spare-SRAM / TMEM de-aliasing (`SharedNode::Union` -> disjoint
//!   `SharedNode::Seq` and `acc_slots = 2` ping-pong when SRAM fits).
//! - `[ZHXL26]` equality-saturation `expr_opt` over every `TileOp::Map`.
//! - Dead identity `Relayout` folding.

use alloc::string::String;
use alloc::vec::Vec;

use super::super::egraph::expr_opt;
use super::super::layout::{SharedNode, SharedPlan};
use super::super::uop::PrecisionContract;
use super::graph::{TileGraph, TileOp};
use super::liveness::reg_report;
use super::target::TileTarget;

/// Configuration for [`opt_graph`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptConfig {
    pub contract: PrecisionContract,
    /// Conditional online-softmax rescaling threshold (`[ZHS+26]`, default
    /// `8.0`).
    pub rescale_tau: f32,
    /// Fraction of `exp2` lanes routed to degree-3 Horner FMA (`[ZHS+26]`,
    /// `0.0..=0.25`).
    pub exp2_fma_frac: f32,
    /// Upgrade `SharedNode::Union` / `acc_slots` when target SRAM has headroom.
    pub dealias_sram: bool,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            contract: PrecisionContract::EXACT,
            rescale_tau: 8.0,
            exp2_fma_frac: 0.25,
            dealias_sram: true,
        }
    }
}

/// Summary of rewrites applied by [`opt_graph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptReport {
    pub folded_relayouts: u32,
    pub egraph_maps: u32,
    pub dealiased_unions: u32,
    pub ping_pong_loops: u32,
    pub cond_rescale: bool,
    pub partial_fma_exp2: bool,
}

fn rewrite_ops(ops: &mut Vec<TileOp>, contract: PrecisionContract, rep: &mut OptReport) {
    let mut out = Vec::with_capacity(ops.len());
    for mut op in core::mem::take(ops) {
        match &mut op {
            TileOp::Relayout { src, dst } if src == dst => {
                rep.folded_relayouts += 1;
                continue;
            }
            TileOp::Map { expr, .. } => {
                let opt = expr_opt(expr, contract);
                if opt != *expr {
                    *expr = opt;
                    rep.egraph_maps += 1;
                }
            }
            TileOp::RangeLoop { roles, .. } | TileOp::StageLoop { roles, .. } => {
                for (_, body) in roles {
                    rewrite_ops(body, contract, rep);
                }
            }
            TileOp::WarpMap(roles) => {
                for (_, body) in roles {
                    rewrite_ops(body, contract, rep);
                }
            }
            TileOp::ProfileRegion { body, .. } => {
                rewrite_ops(body, contract, rep);
            }
            _ => {}
        }
        out.push(op);
    }
    *ops = out;
}

fn dealias_node(node: &SharedNode, limit: u32) -> Option<SharedNode> {
    match node {
        SharedNode::Union(children) if children.len() >= 2 => {
            let seq = SharedNode::Seq(children.clone());
            if SharedPlan::compile(&seq, limit).is_ok() {
                Some(seq)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn has_softmax(ops: &[TileOp]) -> bool {
    ops.iter().any(|op| match op {
        TileOp::ProfileRegion { name, body } => *name == "online_softmax" || has_softmax(body),
        TileOp::RangeLoop { roles, .. } | TileOp::StageLoop { roles, .. } => {
            roles.iter().any(|(_, b)| has_softmax(b))
        }
        TileOp::WarpMap(roles) => roles.iter().any(|(_, b)| has_softmax(b)),
        _ => false,
    })
}

fn upgrade_pingpong(ops: &mut [TileOp], rep: &mut OptReport) {
    for op in ops {
        if let TileOp::StageLoop {
            acc_slots,
            ping_pong,
            ..
        } = op
            && *acc_slots == 1
        {
            *acc_slots = 2;
            *ping_pong = true;
            rep.ping_pong_loops += 1;
        }
    }
}

/// Run the unified target-parameterized optimization pass on `g` once prior
/// to CPU, Metal 4, or CUDA TileIR lowering.
pub fn opt_graph(
    g: &mut TileGraph,
    target: TileTarget,
    cfg: OptConfig,
) -> Result<OptReport, String> {
    let mut rep = OptReport::default();
    rewrite_ops(&mut g.ops, cfg.contract, &mut rep);

    // Spare-SRAM de-aliasing (Colfax hdim=64 / decode S-P ping-pong):
    // convert Union -> Seq when the disjoint layout fits strictly in SRAM.
    if cfg.dealias_sram
        && let Some(seq) = dealias_node(&g.shared_tree, target.sram_limit())
    {
        g.shared_tree = seq;
        rep.dealiased_unions += 1;
        g.hints.dealiased = true;
    }

    // Check live register headroom before enabling FA4 `[ZHS+26]` passes.
    let regs = reg_report(g, target);
    let headroom = regs.max_regs.saturating_sub(regs.peak_regs);

    if has_softmax(&g.ops) && cfg.contract.relax_fp {
        g.hints.rescale_tau = Some(cfg.rescale_tau);
        rep.cond_rescale = true;
        // Partial FMA `exp2` emulation only when SFU-bound and register
        // headroom >= 12 GPRs so we never induce spills (`[ZHS+26]`, Sec. 3.1).
        if target.sfu_bound() && headroom >= 12 && cfg.exp2_fma_frac > 0.0 {
            g.hints.exp2_fma_frac = cfg.exp2_fma_frac.clamp(0.0, 0.25);
            rep.partial_fma_exp2 = true;
        }
        // Upgrade single-slot attention loop to 2-slot S/P ping-pong when
        // target has spare SRAM/TMEM capacity.
        if !target.direct_mma() && cfg.dealias_sram {
            upgrade_pingpong(&mut g.ops, &mut rep);
        }
    }

    Ok(rep)
}
