//! Pure `#![no_std]` equality-saturation optimizer and automatic `Expr::Let`
//! extractor over `baux::ir::Expr` (`EquiForge`, arXiv:2609.12330).
//!
//! Every algebraic rewrite rule is backed by a denotational soundness theorem
//! in `BauxResearch.Semantics.Flow`.

use alloc::collections::BTreeMap;

use crate::uop::{Expr, KernelSpec, Pattern, PrecisionContract};

mod extract;
mod graph;
mod rewrite;

/// Optimize a pure functional [`Expr`] via bounded equality saturation and
/// cost-guided `Expr::Let` DAG extraction (exact contract: no FP-changing
/// rewrites fire).
pub fn opt_expr(e: &Expr) -> Expr {
    expr_opt(e, PrecisionContract::EXACT)
}

/// Contract-gated [`opt_expr`]: approximate (FP-changing) rules fire only
/// when `contract` budgets FP relaxation.
pub fn expr_opt(e: &Expr, contract: PrecisionContract) -> Expr {
    let mut eg = graph::EGraph::new(256);
    eg.approx = contract.relax_fp;
    let root = eg.insert_expr(e, &BTreeMap::new());
    eg.rebuild();
    rewrite::saturate(&mut eg, 6);
    extract::extract(&eg, root)
}

/// Optimize every expression body inside a [`KernelSpec`] while preserving its
/// signature, access contract, and launch schedule (exact contract).
pub fn opt_kernel(spec: &KernelSpec) -> KernelSpec {
    kernel_opt(spec, PrecisionContract::EXACT)
}

/// Contract-gated [`opt_kernel`].
pub fn kernel_opt(spec: &KernelSpec, contract: PrecisionContract) -> KernelSpec {
    let mut out = spec.clone();
    out.pattern = match &spec.pattern {
        Pattern::Map { rows, cols, stores } => Pattern::Map {
            rows: *rows,
            cols: *cols,
            stores: stores
                .iter()
                .map(|(b, e)| (*b, expr_opt(e, contract)))
                .collect(),
        },
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => Pattern::RowReduce {
            rows: *rows,
            cols: *cols,
            op: *op,
            map_in: expr_opt(map_in, contract),
            out_buf: *out_buf,
            post: post
                .iter()
                .map(|(b, e)| (*b, expr_opt(e, contract)))
                .collect(),
        },
        Pattern::Gemm {
            m,
            n,
            k,
            batch,
            trans_a,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
        } => Pattern::Gemm {
            m: *m,
            n: *n,
            k: *k,
            batch: *batch,
            trans_a: *trans_a,
            trans_b: *trans_b,
            accum: *accum,
            a_buf: *a_buf,
            b_buf: *b_buf,
            c_buf: *c_buf,
            alpha_param: *alpha_param,
            epilogue: epilogue.as_ref().map(|e| expr_opt(e, contract)),
        },
        other => other.clone(),
    };
    out
}

#[cfg(test)]
mod tests;
