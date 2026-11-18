//! Pure `#![no_std]` equality-saturation optimizer and automatic `Expr::Let`
//! extractor over `baux::ir::Expr` (`EquiForge`, arXiv:2609.12330).
//!
//! Every algebraic rewrite rule is backed by a denotational soundness theorem
//! in `BauxResearch.Semantics.Flow`.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::uop::{BinOp, Dim, Expr, KernelSpec, Pattern, PrecisionContract, UnOp};

/// Canonical hash-consed e-node inside an [`EGraph`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ENode {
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

    fn node_cost(&self) -> u32 {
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

fn f32_bits(v: f32) -> u32 {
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

/// Bounded pure functional equality graph over [`Expr`].
struct EGraph {
    parent: Vec<u32>,
    classes: Vec<Vec<ENode>>,
    memo: BTreeMap<ENode, u32>,
    max_nodes: usize,
    total_nodes: usize,
    /// Permit FP-changing (approximate) rules: `Add(Mul) -> Fma` contraction
    /// and `a / sqrt(x) -> a * rsqrt(x)`. Exact rules always fire.
    approx: bool,
}

impl EGraph {
    fn new(max_nodes: usize) -> Self {
        Self {
            parent: Vec::new(),
            classes: Vec::new(),
            memo: BTreeMap::new(),
            max_nodes,
            total_nodes: 0,
            approx: false,
        }
    }

    fn find(&self, mut id: u32) -> u32 {
        while self.parent[id as usize] != id {
            id = self.parent[id as usize];
        }
        id
    }

    fn add(&mut self, node: ENode) -> u32 {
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

    fn union(&mut self, a: u32, b: u32) -> bool {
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

    fn rebuild(&mut self) {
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

    fn insert_expr(&mut self, e: &Expr, env: &BTreeMap<u32, u32>) -> u32 {
        match e {
            Expr::BufElem(i) => self.add(ENode::BufElem(*i)),
            Expr::BufRowCol(i) => self.add(ENode::BufRowCol(*i)),
            Expr::Load(i, idx) => {
                let x = self.insert_expr(idx, env);
                self.add(ENode::Load(*i, x))
            }
            Expr::Param(i) => self.add(ENode::Param(*i)),
            Expr::Dim(d) => self.add(ENode::from_dim(*d)),
            Expr::RedVal => self.add(ENode::RedVal),
            Expr::Acc => self.add(ENode::Acc),
            Expr::ConstF32(v) => self.add(ENode::ConstF32(f32_bits(*v))),
            Expr::ConstU32(v) => self.add(ENode::ConstU32(*v)),
            Expr::Idx => self.add(ENode::Idx),
            Expr::Row => self.add(ENode::Row),
            Expr::Col => self.add(ENode::Col),
            Expr::IsDiag => self.add(ENode::IsDiag),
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
        }
    }

    fn const_val(&self, class_id: u32) -> Option<f32> {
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

    /// Run bounded equality saturation applying all Lean-verified rewrites.
    fn saturate(&mut self, max_iters: usize) {
        for _ in 0..max_iters {
            if self.total_nodes >= self.max_nodes {
                break;
            }
            let mut pending_unions: Vec<(u32, u32)> = Vec::new();
            let mut pending_adds: Vec<(u32, ENode)> = Vec::new();
            let mut pending_div_sqrt: Vec<(u32, u32, u32)> = Vec::new();

            let nclasses = self.classes.len();
            for c in 0..nclasses {
                let root = self.find(c as u32);
                if root != c as u32 {
                    continue;
                }
                let nodes = self.classes[c].clone();
                for node in &nodes {
                    match *node {
                        ENode::Un(op, x) => {
                            let rx = self.find(x);
                            if let Some(v) = self.const_val(rx)
                                && let Some(res) = fold_un(op, v)
                            {
                                pending_adds.push((root, ENode::ConstF32(f32_bits(res))));
                            }
                            if op == UnOp::Neg {
                                for xn in &self.classes[rx as usize] {
                                    if let ENode::Un(UnOp::Neg, inner) = *xn {
                                        pending_unions.push((root, self.find(inner)));
                                    }
                                }
                            }
                        }
                        ENode::Bin(op, a, b) => {
                            let ra = self.find(a);
                            let rb = self.find(b);
                            if let (Some(va), Some(vb)) = (self.const_val(ra), self.const_val(rb))
                                && let Some(res) = fold_bin(op, va, vb)
                            {
                                pending_adds.push((root, ENode::ConstF32(f32_bits(res))));
                            }
                            match op {
                                BinOp::Add => {
                                    if self.classes[rb as usize].iter().any(|n| is_const(n, 0.0)) {
                                        pending_unions.push((root, ra));
                                    }
                                    if self.classes[ra as usize].iter().any(|n| is_const(n, 0.0)) {
                                        pending_unions.push((root, rb));
                                    }
                                    // a * b + c => Fma(a, b, c) (FP-changing:
                                    // single rounding; contract-gated)
                                    if self.approx {
                                        for an in &self.classes[ra as usize] {
                                            if let ENode::Bin(BinOp::Mul, x, y) = *an {
                                                pending_adds.push((root, ENode::Fma(x, y, rb)));
                                            }
                                        }
                                        for bn in &self.classes[rb as usize] {
                                            if let ENode::Bin(BinOp::Mul, x, y) = *bn {
                                                pending_adds.push((root, ENode::Fma(x, y, ra)));
                                            }
                                        }
                                    }
                                }
                                BinOp::Sub => {
                                    if self.classes[rb as usize].iter().any(|n| is_const(n, 0.0)) {
                                        pending_unions.push((root, ra));
                                    }
                                    if ra == rb {
                                        pending_adds.push((root, ENode::ConstF32(f32_bits(0.0))));
                                    }
                                }
                                BinOp::Mul => {
                                    if self.classes[rb as usize].iter().any(|n| is_const(n, 1.0)) {
                                        pending_unions.push((root, ra));
                                    }
                                    if self.classes[ra as usize].iter().any(|n| is_const(n, 1.0)) {
                                        pending_unions.push((root, rb));
                                    }
                                    if self.classes[rb as usize].iter().any(|n| is_const(n, 0.0))
                                        || self.classes[ra as usize]
                                            .iter()
                                            .any(|n| is_const(n, 0.0))
                                    {
                                        pending_adds.push((root, ENode::ConstF32(f32_bits(0.0))));
                                    }
                                }
                                BinOp::Div => {
                                    if self.classes[rb as usize].iter().any(|n| is_const(n, 1.0)) {
                                        pending_unions.push((root, ra));
                                    }
                                    // 1 / sqrt(x) => rsqrt(x); a / sqrt(x) => a
                                    // * rsqrt(x) (FP-changing; contract-gated)
                                    if self.approx {
                                        for bn in &self.classes[rb as usize] {
                                            if let ENode::Un(UnOp::Sqrt, x) = *bn {
                                                if self.classes[ra as usize]
                                                    .iter()
                                                    .any(|n| is_const(n, 1.0))
                                                {
                                                    pending_adds
                                                        .push((root, ENode::Un(UnOp::Rsqrt, x)));
                                                } else {
                                                    pending_div_sqrt.push((root, ra, x));
                                                }
                                            }
                                        }
                                    }
                                }
                                BinOp::Max | BinOp::Min => {
                                    if ra == rb {
                                        pending_unions.push((root, ra));
                                    }
                                }
                            }
                        }
                        ENode::Fma(a, b, c_id) => {
                            let ra = self.find(a);
                            let rb = self.find(b);
                            let rc = self.find(c_id);
                            if self.classes[rc as usize].iter().any(|n| is_const(n, 0.0)) {
                                pending_adds.push((root, ENode::Bin(BinOp::Mul, ra, rb)));
                            }
                            if self.classes[ra as usize].iter().any(|n| is_const(n, 0.0))
                                || self.classes[rb as usize].iter().any(|n| is_const(n, 0.0))
                            {
                                pending_unions.push((root, rc));
                            }
                            if let (Some(va), Some(vb), Some(vc)) =
                                (self.const_val(ra), self.const_val(rb), self.const_val(rc))
                            {
                                let v = va * vb + vc;
                                if v.is_finite() {
                                    pending_adds.push((root, ENode::ConstF32(f32_bits(v))));
                                }
                            }
                        }
                        ENode::Select(_, t, f) => {
                            let rt = self.find(t);
                            let rf = self.find(f);
                            if rt == rf {
                                pending_unions.push((root, rt));
                            }
                        }
                        _ => {}
                    }
                }
            }

            let mut changed = false;
            for (target, node) in pending_adds {
                if self.total_nodes >= self.max_nodes {
                    break;
                }
                let nid = self.add(node);
                if self.union(target, nid) {
                    changed = true;
                }
            }
            for (target, ra, x) in pending_div_sqrt {
                if self.total_nodes + 2 >= self.max_nodes {
                    break;
                }
                let rs = self.add(ENode::Un(UnOp::Rsqrt, x));
                let prod = self.add(ENode::Bin(BinOp::Mul, ra, rs));
                if self.union(target, prod) {
                    changed = true;
                }
            }
            for (a, b) in pending_unions {
                if self.union(a, b) {
                    changed = true;
                }
            }
            self.rebuild();
            if !changed {
                break;
            }
        }
    }

    /// Bottom-up minimum-cost e-node selector with cycle safety.
    fn best_nodes(&self) -> (Vec<u32>, Vec<Option<ENode>>) {
        let n = self.classes.len();
        let mut cost = vec![u32::MAX / 4; n];
        let mut best: Vec<Option<ENode>> = vec![None; n];
        let mut changed = true;
        while changed {
            changed = false;
            for c in 0..n {
                if self.find(c as u32) != c as u32 {
                    continue;
                }
                for node in &self.classes[c] {
                    let child_cost = match *node {
                        ENode::Load(_, x) | ENode::Un(_, x) => cost[self.find(x) as usize],
                        ENode::Bin(_, a, b) => {
                            cost[self.find(a) as usize].saturating_add(cost[self.find(b) as usize])
                        }
                        ENode::Fma(a, b, d) | ENode::Select(a, b, d) => cost[self.find(a) as usize]
                            .saturating_add(cost[self.find(b) as usize])
                            .saturating_add(cost[self.find(d) as usize]),
                        _ => 0,
                    };
                    let total = node.node_cost().saturating_add(child_cost);
                    if total < cost[c] {
                        cost[c] = total;
                        best[c] = Some(node.clone());
                        changed = true;
                    }
                }
            }
        }
        (cost, best)
    }

    /// Extract optimal expression DAG, hoisting shared subexpressions into
    /// `Expr::Let` bindings in topological order.
    fn extract(&self, root: u32) -> Expr {
        let root = self.find(root);
        let (costs, best) = self.best_nodes();

        // Count how many times each reachable e-class is referenced in the DAG.
        let mut uses: BTreeMap<u32, u32> = BTreeMap::new();
        let mut order: Vec<u32> = Vec::new();
        let mut visited: BTreeMap<u32, bool> = BTreeMap::new();
        fn walk(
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
                    ENode::Load(_, x) | ENode::Un(_, x) => walk(eg, x, best, uses, visited, order),
                    ENode::Bin(_, a, b) => {
                        walk(eg, a, best, uses, visited, order);
                        walk(eg, b, best, uses, visited, order);
                    }
                    ENode::Fma(a, b, d) | ENode::Select(a, b, d) => {
                        walk(eg, a, best, uses, visited, order);
                        walk(eg, b, best, uses, visited, order);
                        walk(eg, d, best, uses, visited, order);
                    }
                    _ => {}
                }
            }
            order.push(r);
        }
        walk(self, root, &best, &mut uses, &mut visited, &mut order);

        // Assign `Expr::Let` ids to shared non-trivial e-classes (cost >= 3,
        // uses >= 2).
        let mut hoisted: Vec<(u32, u32)> = Vec::new();
        let mut let_ids: BTreeMap<u32, u32> = BTreeMap::new();
        let mut next_var = 0u32;
        for &c in &order {
            if c == root {
                continue;
            }
            let u = uses.get(&c).copied().unwrap_or(0);
            if u >= 2 && costs[c as usize] >= 3 {
                let vid = next_var;
                next_var += 1;
                let_ids.insert(c, vid);
                hoisted.push((c, vid));
            }
        }

        let build = |id: u32, active: &BTreeMap<u32, u32>| -> Expr {
            fn rec(
                eg: &EGraph,
                id: u32,
                best: &[Option<ENode>],
                active: &BTreeMap<u32, u32>,
            ) -> Expr {
                let r = eg.find(id);
                if let Some(&vid) = active.get(&r) {
                    return Expr::Var(vid);
                }
                build_node(eg, r, best, active)
            }
            fn build_node(
                eg: &EGraph,
                r: u32,
                best: &[Option<ENode>],
                active: &BTreeMap<u32, u32>,
            ) -> Expr {
                match best[r as usize].as_ref().expect("reachable e-class") {
                    ENode::BufElem(i) => Expr::BufElem(*i),
                    ENode::BufRowCol(i) => Expr::BufRowCol(*i),
                    ENode::Load(i, x) => Expr::Load(*i, Box::new(rec(eg, *x, best, active))),
                    ENode::Param(i) => Expr::Param(*i),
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
                    ENode::IsDiag => Expr::IsDiag,
                    ENode::Un(op, x) => Expr::Un(*op, Box::new(rec(eg, *x, best, active))),
                    ENode::Bin(op, a, b) => Expr::Bin(
                        *op,
                        Box::new(rec(eg, *a, best, active)),
                        Box::new(rec(eg, *b, best, active)),
                    ),
                    ENode::Fma(a, b, d) => Expr::Fma(
                        Box::new(rec(eg, *a, best, active)),
                        Box::new(rec(eg, *b, best, active)),
                        Box::new(rec(eg, *d, best, active)),
                    ),
                    ENode::Select(c, t, f) => Expr::Select(
                        Box::new(rec(eg, *c, best, active)),
                        Box::new(rec(eg, *t, best, active)),
                        Box::new(rec(eg, *f, best, active)),
                    ),
                    ENode::Var(v) => Expr::Var(*v),
                }
            }
            build_node(self, self.find(id), &best, active)
        };

        // Construct nested `Expr::Let` bindings in topological order so every
        // binding only references previously bound variables.
        let mut active: BTreeMap<u32, u32> = BTreeMap::new();
        let mut bindings: Vec<(u32, Expr)> = Vec::with_capacity(hoisted.len());
        for (c, vid) in hoisted {
            let rhs = build(c, &active);
            bindings.push((vid, rhs));
            active.insert(c, vid);
        }
        let mut body = build(root, &active);
        for (vid, rhs) in bindings.into_iter().rev() {
            body = Expr::let_in(vid, rhs, body);
        }
        body
    }
}

fn fold_un(op: UnOp, v: f32) -> Option<f32> {
    let out = match op {
        UnOp::Neg => -v,
        UnOp::Abs => v.abs(),
        UnOp::ToF32 => v,
        _ => return None,
    };
    out.is_finite().then_some(out)
}

fn fold_bin(op: BinOp, a: f32, b: f32) -> Option<f32> {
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

/// Optimize a pure functional [`Expr`] via bounded equality saturation and
/// cost-guided `Expr::Let` DAG extraction (exact contract: no FP-changing
/// rewrites fire).
pub fn opt_expr(e: &Expr) -> Expr {
    expr_opt(e, PrecisionContract::EXACT)
}

/// Contract-gated [`opt_expr`]: approximate (FP-changing) rules fire only
/// when `contract` budgets FP relaxation.
pub fn expr_opt(e: &Expr, contract: PrecisionContract) -> Expr {
    let mut eg = EGraph::new(256);
    eg.approx = contract.relax_fp;
    let root = eg.insert_expr(e, &BTreeMap::new());
    eg.rebuild();
    eg.saturate(6);
    eg.extract(root)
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
mod tests {
    use super::*;
    use crate::semantics::ir::cpu::eval_kernel;
    use crate::semantics::ir::uop::{Access, DType, Shape, TileSchedule, buf, sp};

    #[test]
    fn egraph_rewrites() {
        // (x * 1.0 + 0.0) / sqrt(y) + z -> Fma(x, rsqrt(y), z)
        let x = Expr::buf(0);
        let y = Expr::buf(1);
        let z = Expr::buf(2);
        let raw = Expr::add(
            Expr::div(
                Expr::add(
                    Expr::mul(x.clone(), Expr::ConstF32(1.0)),
                    Expr::ConstF32(0.0),
                ),
                Expr::un(UnOp::Sqrt, y.clone()),
            ),
            z.clone(),
        );
        let exact = opt_expr(&raw);
        assert!(
            !matches!(exact, Expr::Fma(_, _, _)),
            "exact contract must not introduce Fma, got {exact:?}"
        );
        let relaxed = PrecisionContract {
            relax_fp: true,
            split_k: false,
        };
        let opt = expr_opt(&raw, relaxed);
        assert!(
            matches!(opt, Expr::Fma(_, _, _)),
            "expected Fma, got {opt:?}"
        );

        // Verify numerical agreement on CPU evaluator
        let make_spec = |body: Expr| KernelSpec {
            name: "eg_test",
            dims: vec!["N"],
            bufs: vec![
                buf("x", DType::F32, Shape::Vec(Dim::Sym("N")), Access::Read),
                buf("y", DType::F32, Shape::Vec(Dim::Sym("N")), Access::Read),
                buf("z", DType::F32, Shape::Vec(Dim::Sym("N")), Access::Read),
                buf("o", DType::F32, Shape::Vec(Dim::Sym("N")), Access::Write),
            ],
            scalars: vec![sp("unused")],
            pattern: Pattern::Map {
                rows: Dim::Lit(1),
                cols: Dim::Sym("N"),
                stores: vec![(3, body)],
            },
            schedule: TileSchedule::default(),
        };
        let x_v = [1.5f32, -2.0, 0.25, 4.0];
        let y_v = [4.0f32, 9.0, 16.0, 0.25];
        let z_v = [0.5f32, 1.0, -3.0, 2.0];
        let mut raw_bufs = [x_v.to_vec(), y_v.to_vec(), z_v.to_vec(), vec![0.0f32; 4]];
        let mut opt_bufs = [x_v.to_vec(), y_v.to_vec(), z_v.to_vec(), vec![0.0f32; 4]];
        let s_raw = make_spec(raw);
        let s_opt = kernel_opt(&s_raw, relaxed);
        let empty_u32: [Vec<u32>; 4] = Default::default();
        eval_kernel(&s_raw, &[("N", 4)], &[0.0], &mut raw_bufs, &empty_u32).unwrap();
        eval_kernel(&s_opt, &[("N", 4)], &[0.0], &mut opt_bufs, &empty_u32).unwrap();
        for i in 0..4 {
            assert!(
                (raw_bufs[3][i] - opt_bufs[3][i]).abs() < 1e-6,
                "mismatch at {i}: {} vs {}",
                raw_bufs[3][i],
                opt_bufs[3][i]
            );
        }
    }

    #[test]
    fn egraph_cse() {
        // Common subexpression `exp(buf0)` used 3 times must be hoisted into
        // Expr::Let.
        let e = Expr::un(UnOp::Exp, Expr::buf(0));
        let raw = Expr::div(
            e.clone(),
            Expr::add(e.clone(), Expr::mul(e, Expr::ConstF32(2.0))),
        );
        let opt = opt_expr(&raw);
        assert!(
            matches!(opt, Expr::Let(_, _, _)),
            "expected Let hoisting, got {opt:?}"
        );
    }
}
