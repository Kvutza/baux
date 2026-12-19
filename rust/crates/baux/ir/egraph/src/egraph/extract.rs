//! Cost-guided optimal expression DAG extraction with automatic `Expr::Let`
//! hoisting.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::uop::{Dim, Expr};

use super::graph::{EGraph, ENode};

fn child_cost(eg: &EGraph, node: &ENode, cost: &[u64], best: &[Option<ENode>]) -> Option<u64> {
    match *node {
        ENode::Load(_, x) | ENode::Un(_, x) => {
            let rx = eg.find(x) as usize;
            best[rx].as_ref().map(|_| cost[rx])
        }
        ENode::Bin(_, a, b) => {
            let (ra, rb) = (eg.find(a) as usize, eg.find(b) as usize);
            (best[ra].is_some() && best[rb].is_some()).then(|| cost[ra].saturating_add(cost[rb]))
        }
        ENode::Fma(a, b, d) | ENode::Select(a, b, d) => {
            let (ra, rb, rd) = (
                eg.find(a) as usize,
                eg.find(b) as usize,
                eg.find(d) as usize,
            );
            (best[ra].is_some() && best[rb].is_some() && best[rd].is_some())
                .then(|| cost[ra].saturating_add(cost[rb]).saturating_add(cost[rd]))
        }
        _ => Some(0),
    }
}

/// Bottom-up minimum-cost e-node selector with cycle safety.
fn best_nodes(eg: &EGraph) -> (Vec<u64>, Vec<Option<ENode>>) {
    let n = eg.classes.len();
    let mut cost = vec![u64::MAX; n];
    let mut best: Vec<Option<ENode>> = vec![None; n];
    let mut changed = true;
    while changed {
        changed = false;
        for c in 0..n {
            if eg.find(c as u32) != c as u32 {
                continue;
            }
            for node in &eg.classes[c] {
                let Some(cc) = child_cost(eg, node, &cost, &best) else {
                    continue;
                };
                let total = u64::from(node.node_cost()).saturating_add(cc);
                if best[c].is_none() || total < cost[c] {
                    cost[c] = total;
                    best[c] = Some(node.clone());
                    changed = true;
                }
            }
        }
    }
    (cost, best)
}

fn walk_dag(
    eg: &EGraph,
    id: u32,
    best: &[Option<ENode>],
    uses: &mut BTreeMap<u32, u32>,
    visited: &mut BTreeMap<u32, bool>,
    order: &mut Vec<u32>,
) {
    let r = eg.find(id);
    *uses.entry(r).or_insert(0) += 1;
    if visited.contains_key(&r) {
        return;
    }
    visited.insert(r, true);
    if let Some(node) = &best[r as usize] {
        match *node {
            ENode::Load(_, x) | ENode::Un(_, x) => walk_dag(eg, x, best, uses, visited, order),
            ENode::Bin(_, a, b) => {
                walk_dag(eg, a, best, uses, visited, order);
                walk_dag(eg, b, best, uses, visited, order);
            }
            ENode::Fma(a, b, d) | ENode::Select(a, b, d) => {
                walk_dag(eg, a, best, uses, visited, order);
                walk_dag(eg, b, best, uses, visited, order);
                walk_dag(eg, d, best, uses, visited, order);
            }
            _ => {}
        }
    }
    order.push(r);
}

fn leaf_expr(node: &ENode) -> Option<Expr> {
    Some(match node {
        ENode::DimLit(n) => Expr::Dim(Dim::Lit(*n)),
        ENode::DimSym(s) => Expr::Dim(Dim::Sym(s)),
        ENode::DimVar(i) => Expr::Dim(Dim::Var(*i)),
        ENode::RedVal => Expr::RedVal,
        ENode::Acc => Expr::Acc,
        ENode::ConstF32(b) => Expr::ConstF32(f32::from_bits(*b)),
        ENode::ConstU32(v) => Expr::ConstU32(*v),
        ENode::Idx => Expr::Idx,
        ENode::Row => Expr::Row,
        ENode::Col => Expr::Col,
        _ => return None,
    })
}

fn coord_expr(node: &ENode) -> Option<Expr> {
    Some(match node {
        ENode::BufElem(i) => Expr::BufElem(*i),
        ENode::BufRowCol(i) => Expr::BufRowCol(*i),
        ENode::Param(i) => Expr::Param(*i),
        ENode::IsDiag => Expr::IsDiag,
        ENode::Var(v) => Expr::Var(*v),
        _ => return None,
    })
}

fn rec_expr(eg: &EGraph, id: u32, best: &[Option<ENode>], active: &BTreeMap<u32, u32>) -> Expr {
    let r = eg.find(id);
    if let Some(&vid) = active.get(&r) {
        return Expr::Var(vid);
    }
    build_node(eg, r, best, active)
}

fn build_node(eg: &EGraph, r: u32, best: &[Option<ENode>], active: &BTreeMap<u32, u32>) -> Expr {
    let node = best[r as usize].as_ref().expect("reachable e-class");
    if let Some(e) = leaf_expr(node) {
        return e;
    }
    if let Some(e) = coord_expr(node) {
        return e;
    }
    match node {
        ENode::Load(i, x) => Expr::Load(*i, Box::new(rec_expr(eg, *x, best, active))),
        ENode::Un(op, x) => Expr::Un(*op, Box::new(rec_expr(eg, *x, best, active))),
        ENode::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(rec_expr(eg, *a, best, active)),
            Box::new(rec_expr(eg, *b, best, active)),
        ),
        ENode::Fma(a, b, d) => Expr::Fma(
            Box::new(rec_expr(eg, *a, best, active)),
            Box::new(rec_expr(eg, *b, best, active)),
            Box::new(rec_expr(eg, *d, best, active)),
        ),
        ENode::Select(c, t, f) => Expr::Select(
            Box::new(rec_expr(eg, *c, best, active)),
            Box::new(rec_expr(eg, *t, best, active)),
            Box::new(rec_expr(eg, *f, best, active)),
        ),
        _ => unreachable!("handled by leaf_expr / coord_expr"),
    }
}

/// Extract optimal expression DAG, hoisting shared subexpressions into
/// `Expr::Let` bindings in topological order.
pub(super) fn extract(eg: &EGraph, root: u32) -> Expr {
    let root = eg.find(root);
    let (costs, best) = best_nodes(eg);

    // Count how many times each reachable e-class is referenced in the DAG.
    let mut uses: BTreeMap<u32, u32> = BTreeMap::new();
    let mut order: Vec<u32> = Vec::new();
    let mut visited: BTreeMap<u32, bool> = BTreeMap::new();
    walk_dag(eg, root, &best, &mut uses, &mut visited, &mut order);

    // Assign `Expr::Let` ids to shared non-trivial e-classes (cost >= 3,
    // uses >= 2).
    let mut hoisted: Vec<(u32, u32)> = Vec::new();
    let mut next_var = 0u32;
    for &c in &order {
        if c == root {
            continue;
        }
        let u = uses.get(&c).copied().unwrap_or(0);
        if u >= 2 && costs[c as usize] >= 3 {
            hoisted.push((c, next_var));
            next_var += 1;
        }
    }

    // Construct nested `Expr::Let` bindings in topological order so every
    // binding only references previously bound variables.
    let mut active: BTreeMap<u32, u32> = BTreeMap::new();
    let mut bindings: Vec<(u32, Expr)> = Vec::with_capacity(hoisted.len());
    for (c, vid) in hoisted {
        let rhs = build_node(eg, eg.find(c), &best, &active);
        bindings.push((vid, rhs));
        active.insert(c, vid);
    }
    let mut body = build_node(eg, eg.find(root), &best, &active);
    for (vid, rhs) in bindings.into_iter().rev() {
        body = Expr::let_in(vid, rhs, body);
    }
    body
}
