//! Hash-consed e-node representation, cost model, scalar constant folding, and
//! bounded pure functional equality graph (`EGraph`).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::uop::{BinOp, Dim, Expr, UnOp};

/// Canonical hash-consed e-node inside an [`EGraph`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum ENode {
    BufElem(usize),
    BufRowCol(usize),
    Load(usize, u32),
    Param(usize),
    DimLit(u32),
    DimSym(&'static str),
    DimVar(u16),
    RedVal,
    Acc,
    ConstF32(u32),
    ConstU32(u32),
    Idx,
    Row,
    Col,
    IsDiag,
    Un(UnOp, u32),
    Bin(BinOp, u32, u32),
    Fma(u32, u32, u32),
    Select(u32, u32, u32),
    Var(u32),
}

impl ENode {
    fn from_dim(d: Dim) -> Self {
        match d {
            Dim::Lit(n) => Self::DimLit(n),
            Dim::Sym(s) => Self::DimSym(s),
            Dim::Var(i) => Self::DimVar(i),
        }
    }

    fn map_ids(&self, f: impl Fn(u32) -> u32) -> Self {
        match *self {
            Self::Load(b, x) => Self::Load(b, f(x)),
            Self::Un(op, x) => Self::Un(op, f(x)),
            Self::Bin(op, a, b) => {
                let (na, nb) = (f(a), f(b));
                if is_comm(op) && nb < na {
                    Self::Bin(op, nb, na)
                } else {
                    Self::Bin(op, na, nb)
                }
            }
            Self::Fma(a, b, c) => {
                let (na, nb, nc) = (f(a), f(b), f(c));
                if nb < na {
                    Self::Fma(nb, na, nc)
                } else {
                    Self::Fma(na, nb, nc)
                }
            }
            Self::Select(c, t, e) => Self::Select(f(c), f(t), f(e)),
            ref leaf => leaf.clone(),
        }
    }

    pub(super) fn node_cost(&self) -> u32 {
        match self {
            Self::ConstF32(_)
            | Self::ConstU32(_)
            | Self::Param(_)
            | Self::DimLit(_)
            | Self::DimSym(_)
            | Self::DimVar(_)
            | Self::RedVal
            | Self::Acc
            | Self::Idx
            | Self::Row
            | Self::Col
            | Self::IsDiag
            | Self::Var(_) => 1,
            Self::BufElem(_) | Self::BufRowCol(_) => 2,
            Self::Load(_, _) => 4,
            Self::Un(UnOp::Neg | UnOp::Abs | UnOp::ToF32 | UnOp::ToF16, _) => 1,
            Self::Un(UnOp::Rsqrt, _) => 3,
            Self::Un(UnOp::Sqrt | UnOp::Exp | UnOp::Log | UnOp::Tanh, _) => 5,
            Self::Bin(BinOp::Div, _, _) => 6,
            Self::Bin(_, _, _) => 2,
            Self::Fma(_, _, _) => 3,
            Self::Select(_, _, _) => 3,
        }
    }
}

fn is_comm(op: BinOp) -> bool {
    matches!(op, BinOp::Add | BinOp::Mul | BinOp::Max | BinOp::Min)
}

pub(super) fn f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

fn is_const(n: &ENode, target: f32) -> bool {
    match n {
        ENode::ConstF32(bits) => {
            let v = f32::from_bits(*bits);
            v.is_finite() && v == target
        }
        _ => false,
    }
}

pub(super) fn fold_un(op: UnOp, v: f32) -> Option<f32> {
    let out = match op {
        UnOp::Neg => -v,
        UnOp::Abs => v.abs(),
        UnOp::ToF32 => v,
        _ => return None,
    };
    out.is_finite().then_some(out)
}

pub(super) fn fold_bin(op: BinOp, a: f32, b: f32) -> Option<f32> {
    let out = match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div if b != 0.0 => a / b,
        BinOp::Div => return None,
        BinOp::Max => a.max(b),
        BinOp::Min => a.min(b),
    };
    out.is_finite().then_some(out)
}

/// Bounded pure functional equality graph over [`Expr`].
pub(super) struct EGraph {
    parent: Vec<u32>,
    pub(super) classes: Vec<Vec<ENode>>,
    memo: BTreeMap<ENode, u32>,
    pub(super) max_nodes: usize,
    pub(super) total_nodes: usize,
    /// Permit FP-changing (approximate) rules: `Add(Mul) -> Fma` contraction
    /// and `a / sqrt(x) -> a * rsqrt(x)`. Exact rules always fire.
    pub(super) approx: bool,
}

fn leaf_node(e: &Expr) -> Option<ENode> {
    Some(match e {
        Expr::Param(i) => ENode::Param(*i),
        Expr::Dim(d) => ENode::from_dim(*d),
        Expr::RedVal => ENode::RedVal,
        Expr::Acc => ENode::Acc,
        Expr::ConstF32(v) => ENode::ConstF32(f32_bits(*v)),
        Expr::ConstU32(v) => ENode::ConstU32(*v),
        Expr::Idx => ENode::Idx,
        Expr::Row => ENode::Row,
        Expr::Col => ENode::Col,
        Expr::IsDiag => ENode::IsDiag,
        _ => return None,
    })
}

impl EGraph {
    pub(super) fn new(max_nodes: usize) -> Self {
        Self {
            parent: Vec::new(),
            classes: Vec::new(),
            memo: BTreeMap::new(),
            max_nodes,
            total_nodes: 0,
            approx: false,
        }
    }

    pub(super) fn find(&self, mut id: u32) -> u32 {
        while self.parent[id as usize] != id {
            id = self.parent[id as usize];
        }
        id
    }

    pub(super) fn add(&mut self, node: ENode) -> u32 {
        let canon = node.map_ids(|id| self.find(id));
        if let Some(&id) = self.memo.get(&canon) {
            return self.find(id);
        }
        let id = self.parent.len() as u32;
        self.parent.push(id);
        self.classes.push(vec![canon.clone()]);
        self.memo.insert(canon, id);
        self.total_nodes += 1;
        id
    }

    pub(super) fn union(&mut self, a: u32, b: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[drop as usize] = keep;
        let moved = core::mem::take(&mut self.classes[drop as usize]);
        let dst = &mut self.classes[keep as usize];
        for n in moved {
            if !dst.contains(&n) {
                dst.push(n);
            }
        }
        true
    }

    pub(super) fn rebuild(&mut self) {
        let mut changed = true;
        while changed {
            changed = false;
            self.memo.clear();
            let mut merges: Vec<(u32, u32)> = Vec::new();
            let nclasses = self.classes.len();
            for c in 0..nclasses {
                let root = self.find(c as u32);
                if root != c as u32 {
                    continue;
                }
                let nodes = core::mem::take(&mut self.classes[c]);
                let mut dedup = Vec::with_capacity(nodes.len());
                for node in nodes {
                    let cn = node.map_ids(|id| self.find(id));
                    if let Some(&prev) = self.memo.get(&cn) {
                        let pr = self.find(prev);
                        if pr != root {
                            merges.push((root, pr));
                        }
                    } else {
                        self.memo.insert(cn.clone(), root);
                    }
                    if !dedup.contains(&cn) {
                        dedup.push(cn);
                    }
                }
                self.classes[c] = dedup;
            }
            for (a, b) in merges {
                if self.union(a, b) {
                    changed = true;
                }
            }
        }
    }

    pub(super) fn insert_expr(&mut self, e: &Expr, env: &BTreeMap<u32, u32>) -> u32 {
        if let Some(leaf) = leaf_node(e) {
            return self.add(leaf);
        }
        match e {
            Expr::BufElem(i) => self.add(ENode::BufElem(*i)),
            Expr::BufRowCol(i) => self.add(ENode::BufRowCol(*i)),
            Expr::Load(i, idx) => {
                let x = self.insert_expr(idx, env);
                self.add(ENode::Load(*i, x))
            }
            Expr::Un(op, x) => {
                let cx = self.insert_expr(x, env);
                self.add(ENode::Un(*op, cx))
            }
            Expr::Bin(op, a, b) => {
                let ca = self.insert_expr(a, env);
                let cb = self.insert_expr(b, env);
                self.add(ENode::Bin(*op, ca, cb))
            }
            Expr::Fma(a, b, c) => {
                let ca = self.insert_expr(a, env);
                let cb = self.insert_expr(b, env);
                let cc = self.insert_expr(c, env);
                self.add(ENode::Fma(ca, cb, cc))
            }
            Expr::Select(c, t, f) => {
                let cc = self.insert_expr(c, env);
                let ct = self.insert_expr(t, env);
                let cf = self.insert_expr(f, env);
                self.add(ENode::Select(cc, ct, cf))
            }
            Expr::Let(id, rhs, body) => {
                let cr = self.insert_expr(rhs, env);
                let mut inner = env.clone();
                inner.insert(*id, cr);
                self.insert_expr(body, &inner)
            }
            Expr::Var(id) => env
                .get(id)
                .copied()
                .unwrap_or_else(|| self.add(ENode::Var(*id))),
            _ => unreachable!("handled by leaf_node"),
        }
    }

    pub(super) fn const_val(&self, class_id: u32) -> Option<f32> {
        let root = self.find(class_id) as usize;
        for n in &self.classes[root] {
            if let ENode::ConstF32(bits) = *n {
                let v = f32::from_bits(bits);
                if v.is_finite() {
                    return Some(v);
                }
            }
        }
        None
    }

    pub(super) fn has_const(&self, class_id: u32, target: f32) -> bool {
        self.classes[class_id as usize]
            .iter()
            .any(|n| is_const(n, target))
    }
}
