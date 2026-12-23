//! Bounded equality saturation applying Lean-verified algebraic rewrites.

use alloc::vec::Vec;

use crate::uop::{BinOp, UnOp};

use super::graph::{EGraph, ENode, f32_bits, fold_bin, fold_un};

struct Pending {
    unions: Vec<(u32, u32)>,
    adds: Vec<(u32, ENode)>,
    div_sqrt: Vec<(u32, u32, u32)>,
}

impl Pending {
    fn new() -> Self {
        Self {
            unions: Vec::new(),
            adds: Vec::new(),
            div_sqrt: Vec::new(),
        }
    }
}

fn rewrite_un(eg: &EGraph, root: u32, op: UnOp, x: u32, out: &mut Pending) {
    let rx = eg.find(x);
    if let Some(v) = eg.const_val(rx)
        && let Some(res) = fold_un(op, v)
    {
        out.adds.push((root, ENode::ConstF32(f32_bits(res))));
    }
    if op != UnOp::Neg {
        return;
    }
    for xn in &eg.classes[rx as usize] {
        if let ENode::Un(UnOp::Neg, inner) = *xn {
            out.unions.push((root, eg.find(inner)));
        }
    }
}

fn rewrite_add(eg: &EGraph, root: u32, ra: u32, rb: u32, out: &mut Pending) {
    if eg.has_const(rb, 0.0) {
        out.unions.push((root, ra));
    }
    if eg.has_const(ra, 0.0) {
        out.unions.push((root, rb));
    }
    // a * b + c => Fma(a, b, c) (FP-changing: single rounding; contract-gated)
    if !eg.approx {
        return;
    }
    for an in &eg.classes[ra as usize] {
        if let ENode::Bin(BinOp::Mul, x, y) = *an {
            out.adds.push((root, ENode::Fma(x, y, rb)));
        }
    }
    for bn in &eg.classes[rb as usize] {
        if let ENode::Bin(BinOp::Mul, x, y) = *bn {
            out.adds.push((root, ENode::Fma(x, y, ra)));
        }
    }
}

fn rewrite_mul(eg: &EGraph, root: u32, ra: u32, rb: u32, out: &mut Pending) {
    if eg.has_const(rb, 1.0) {
        out.unions.push((root, ra));
    }
    if eg.has_const(ra, 1.0) {
        out.unions.push((root, rb));
    }
    if eg.approx && (eg.has_const(rb, 0.0) || eg.has_const(ra, 0.0)) {
        out.adds.push((root, ENode::ConstF32(f32_bits(0.0))));
    }
}

fn rewrite_div(eg: &EGraph, root: u32, ra: u32, rb: u32, out: &mut Pending) {
    if eg.has_const(rb, 1.0) {
        out.unions.push((root, ra));
    }
    // 1 / sqrt(x) => rsqrt(x); a / sqrt(x) => a * rsqrt(x) (FP-changing;
    // contract-gated)
    if !eg.approx {
        return;
    }
    let one_num = eg.has_const(ra, 1.0);
    for bn in &eg.classes[rb as usize] {
        if let ENode::Un(UnOp::Sqrt, x) = *bn {
            if one_num {
                out.adds.push((root, ENode::Un(UnOp::Rsqrt, x)));
            } else {
                out.div_sqrt.push((root, ra, x));
            }
        }
    }
}

fn rewrite_bin(eg: &EGraph, root: u32, op: BinOp, a: u32, b: u32, out: &mut Pending) {
    let ra = eg.find(a);
    let rb = eg.find(b);
    if let (Some(va), Some(vb)) = (eg.const_val(ra), eg.const_val(rb))
        && let Some(res) = fold_bin(op, va, vb)
    {
        out.adds.push((root, ENode::ConstF32(f32_bits(res))));
    }
    match op {
        BinOp::Add => rewrite_add(eg, root, ra, rb, out),
        BinOp::Sub => {
            if eg.has_const(rb, 0.0) {
                out.unions.push((root, ra));
            }
            if eg.approx && ra == rb {
                out.adds.push((root, ENode::ConstF32(f32_bits(0.0))));
            }
        }
        BinOp::Mul => rewrite_mul(eg, root, ra, rb, out),
        BinOp::Div => rewrite_div(eg, root, ra, rb, out),
        BinOp::Max | BinOp::Min => {
            if ra == rb {
                out.unions.push((root, ra));
            }
        }
    }
}

fn rewrite_fma(eg: &EGraph, root: u32, a: u32, b: u32, c_id: u32, out: &mut Pending) {
    let ra = eg.find(a);
    let rb = eg.find(b);
    let rc = eg.find(c_id);
    if eg.has_const(rc, 0.0) {
        out.adds.push((root, ENode::Bin(BinOp::Mul, ra, rb)));
    }
    if eg.has_const(ra, 0.0) || eg.has_const(rb, 0.0) {
        out.unions.push((root, rc));
    }
    if let (Some(va), Some(vb), Some(vc)) = (eg.const_val(ra), eg.const_val(rb), eg.const_val(rc)) {
        let v = va.mul_add(vb, vc);
        if v.is_finite() {
            out.adds.push((root, ENode::ConstF32(f32_bits(v))));
        }
    }
}

fn rewrite_node(eg: &EGraph, root: u32, node: &ENode, out: &mut Pending) {
    match *node {
        ENode::Un(op, x) => rewrite_un(eg, root, op, x, out),
        ENode::Bin(op, a, b) => rewrite_bin(eg, root, op, a, b, out),
        ENode::Fma(a, b, c_id) => rewrite_fma(eg, root, a, b, c_id, out),
        ENode::Select(_, t, f) => {
            let rt = eg.find(t);
            let rf = eg.find(f);
            if rt == rf {
                out.unions.push((root, rt));
            }
        }
        _ => {}
    }
}

fn collect_step(eg: &EGraph) -> Pending {
    let mut out = Pending::new();
    for c in 0..eg.classes.len() {
        let root = eg.find(c as u32);
        if root != c as u32 {
            continue;
        }
        for node in &eg.classes[c] {
            rewrite_node(eg, root, node, &mut out);
        }
    }
    out
}

fn apply_step(eg: &mut EGraph, pending: Pending) -> bool {
    let mut changed = false;
    for (target, node) in pending.adds {
        if eg.total_nodes >= eg.max_nodes {
            break;
        }
        let nid = eg.add(node);
        if eg.union(target, nid) {
            changed = true;
        }
    }
    for (target, ra, x) in pending.div_sqrt {
        if eg.total_nodes + 2 >= eg.max_nodes {
            break;
        }
        let rs = eg.add(ENode::Un(UnOp::Rsqrt, x));
        let prod = eg.add(ENode::Bin(BinOp::Mul, ra, rs));
        if eg.union(target, prod) {
            changed = true;
        }
    }
    for (a, b) in pending.unions {
        if eg.union(a, b) {
            changed = true;
        }
    }
    eg.rebuild();
    changed
}

/// Run bounded equality saturation applying all Lean-verified rewrites.
pub(super) fn saturate(eg: &mut EGraph, max_iters: usize) {
    for _ in 0..max_iters {
        if eg.total_nodes >= eg.max_nodes {
            break;
        }
        let pending = collect_step(eg);
        if !apply_step(eg, pending) {
            break;
        }
    }
}
