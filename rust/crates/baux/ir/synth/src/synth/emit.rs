//! Symbolic `Expr` compiler lowering pure pointwise and row-reduction
//! subgraphs of [`Graph`] directly into single fused [`KernelSpec`]s.
//!
//! Uses `Expr::Let` sharing for multi-use subexpressions so every graph node
//! is evaluated at most once, preserves exact input/output `DType`s without
//! extra cast kernels, and guarantees strictly in-bounds column indexing for
//! `Slice` / `Pair` composites.

use super::graph::{Axis, Graph, Op, Tensor};
use crate::{Access, BufParam, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf, sp};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Symbolic shape and schedule metadata for fused [`KernelSpec`] emission.
#[derive(Clone, Debug)]
pub struct SymSpec {
    pub name: &'static str,
    pub dims: Vec<&'static str>,
    pub scalars: Vec<&'static str>,
    pub rows: Dim,
    pub cols: Dim,
    pub col_dims: Vec<(u32, Dim)>,
    pub sched: TileSchedule,
}

impl SymSpec {
    pub fn dim_of(&self, val: u32) -> Expr {
        for &(v, d) in &self.col_dims {
            if v == val {
                return Expr::dim(d);
            }
        }
        for &(v, d) in &self.col_dims {
            if v > 1 && val > v && val.is_multiple_of(v) {
                return Expr::mul(Expr::ConstU32(val / v), Expr::dim(d));
            }
        }
        Expr::ConstU32(val)
    }
}

fn shape_for(size: [u32; 2], target: [u32; 2], sym: &SymSpec, is_red: bool) -> Shape {
    if is_red || (size == [target[0], 1] && target[1] > 1) {
        return Shape::Vec(sym.rows);
    }
    match size {
        same if same == target => Shape::Mat(sym.rows, sym.cols),
        [1, 1] => Shape::Scalar,
        [1, c] if c == target[1] => Shape::Vec(sym.cols),
        [1, c] => Shape::Vec(col_sym(c, sym)),
        [r, 1] if r == target[0] => Shape::Vec(sym.rows),
        [_, c] => Shape::Mat(sym.rows, col_sym(c, sym)),
    }
}

fn col_sym(val: u32, sym: &SymSpec) -> Dim {
    for &(v, d) in &sym.col_dims {
        if v == val {
            return d;
        }
    }
    Dim::Lit(val)
}

struct EmitCtx<'a> {
    g: &'a Graph,
    sym: &'a SymSpec,
    target: [u32; 2],
    in_map: BTreeMap<usize, usize>,
    subst: BTreeMap<usize, Expr>,
    red_id: Option<usize>,
    col_e: Expr,
    col_w: u32,
    is_shifted: bool,
    let_gen: u32,
}

impl<'a> EmitCtx<'a> {
    fn uses_count(&self, roots: &[Tensor]) -> BTreeMap<usize, usize> {
        let mut counts = BTreeMap::new();
        let mut seen = BTreeMap::new();
        let mut stack = roots.to_vec();
        while let Some(t) = stack.pop() {
            if self.in_map.contains_key(&t.0)
                || self.subst.contains_key(&t.0)
                || self.red_id == Some(t.0)
            {
                continue;
            }
            if seen.contains_key(&t.0) {
                continue;
            }
            seen.insert(t.0, true);
            for arg in self.g.node_args(t.0) {
                *counts.entry(arg.0).or_insert(0) += 1;
                stack.push(arg);
            }
        }
        counts
    }

    fn share_pair(&mut self, a: Tensor, b: Tensor) -> Result<Option<Expr>, String> {
        let [_, wa] = self.g.shape(a)?;
        let [_, wb] = self.g.shape(b)?;
        if wa == wb && self.col_w == wa.saturating_add(wb) && !self.is_shifted {
            let wa_e = self.sym.dim_of(wa);
            let is_left = Expr::sub(Expr::sub(wa_e.clone(), Expr::c(0.5)), self.col_e.clone());
            let col_f = Expr::sel(
                is_left.clone(),
                self.col_e.clone(),
                Expr::sub(self.col_e.clone(), wa_e),
            );
            let prev_col = core::mem::replace(&mut self.col_e, col_f);
            let prev_w = core::mem::replace(&mut self.col_w, wa);
            let prev_sh = core::mem::replace(&mut self.is_shifted, true);
            let mut env = BTreeMap::new();
            let mut lets = Vec::new();
            let counts = self.uses_count(&[a, b]);
            let ea = self.expr_rec(a, &counts, &mut env, &mut lets)?;
            let eb = self.expr_rec(b, &counts, &mut env, &mut lets)?;
            self.col_e = prev_col;
            self.col_w = prev_w;
            self.is_shifted = prev_sh;
            let mut body = Expr::sel(is_left, ea, eb);
            for (id, rhs) in lets.into_iter().rev() {
                body = Expr::let_in(id, rhs, body);
            }
            return Ok(Some(body));
        }
        Ok(None)
    }

    fn input_expr(&self, slot: usize, size: [u32; 2]) -> Expr {
        if self.is_shifted && size != [1, 1] && size[1] != 1 {
            let stride = self.sym.dim_of(size[1]);
            let col = if size[0] == 1 {
                self.col_e.clone()
            } else {
                return Expr::load(slot, Expr::fma(Expr::Row, stride, self.col_e.clone()));
            };
            return Expr::load(slot, col);
        }
        if size == [1, 1] || size[1] == 1 || size == self.target || size[0] == 1 {
            return Expr::mat(slot);
        }
        let stride = self.sym.dim_of(size[1]);
        Expr::load(slot, Expr::fma(Expr::Row, stride, self.col_e.clone()))
    }

    fn expr_rec(
        &mut self,
        t: Tensor,
        counts: &BTreeMap<usize, usize>,
        env: &mut BTreeMap<usize, u32>,
        lets: &mut Vec<(u32, Expr)>,
    ) -> Result<Expr, String> {
        if let Some(&id) = env.get(&t.0) {
            return Ok(Expr::var(id));
        }
        if let Some(sub) = self.subst.get(&t.0) {
            return Ok(sub.clone());
        }
        if self.red_id == Some(t.0) {
            return Ok(Expr::RedVal);
        }
        let node = self.g.nodes[t.0];
        if let Some(&slot) = self.in_map.get(&t.0) {
            return Ok(self.input_expr(slot, node.size));
        }
        let raw = match node.op {
            Op::Input(i) => return Err(format!("unmapped graph input {i} (tensor {})", t.0)),
            Op::Param(idx) => Expr::param(idx),
            Op::Fill(bits) => Expr::c(f32::from_bits(bits)),
            Op::Cast(_, x) | Op::Expand(x) => self.expr_rec(x, counts, env, lets)?,
            Op::Unary(op, x) => Expr::un(op, self.expr_rec(x, counts, env, lets)?),
            Op::Binary(op, a, b) => {
                let ea = self.expr_rec(a, counts, env, lets)?;
                let eb = self.expr_rec(b, counts, env, lets)?;
                Expr::bin(op, ea, eb)
            }
            Op::Gate(p, a, b) => {
                let ep = self.expr_rec(p, counts, env, lets)?;
                let ea = self.expr_rec(a, counts, env, lets)?;
                let eb = self.expr_rec(b, counts, env, lets)?;
                Expr::sel(ep, ea, eb)
            }
            Op::Slice(x, off) => {
                let base_size = self.g.shape(x)?;
                let base_w = base_size[1];
                let off_e = if off == 0 {
                    self.col_e.clone()
                } else {
                    Expr::add(self.col_e.clone(), self.sym.dim_of(off))
                };
                if let Some(&slot) = self.in_map.get(&x.0) {
                    let stride = self.sym.dim_of(base_w);
                    let idx = if base_size[0] == 1 {
                        off_e
                    } else {
                        Expr::fma(Expr::Row, stride, off_e)
                    };
                    Expr::load(slot, idx)
                } else {
                    let prev_col = core::mem::replace(&mut self.col_e, off_e);
                    let prev_w = core::mem::replace(&mut self.col_w, base_w);
                    let prev_sh = core::mem::replace(&mut self.is_shifted, true);
                    let res = self.expr_rec(x, counts, env, lets)?;
                    self.col_e = prev_col;
                    self.col_w = prev_w;
                    self.is_shifted = prev_sh;
                    res
                }
            }
            Op::Pair(a, b) => {
                if let Some(shared) = self.share_pair(a, b)? {
                    shared
                } else {
                    let [_, wa] = self.g.shape(a)?;
                    let [_, wb] = self.g.shape(b)?;
                    let wa_e = self.sym.dim_of(wa);
                    let is_left =
                        Expr::sub(Expr::sub(wa_e.clone(), Expr::c(0.5)), self.col_e.clone());
                    let col_a = Expr::sel(is_left.clone(), self.col_e.clone(), Expr::ConstU32(0));
                    let col_b = Expr::sel(
                        is_left.clone(),
                        Expr::ConstU32(0),
                        Expr::sub(self.col_e.clone(), wa_e),
                    );
                    let prev_col = core::mem::replace(&mut self.col_e, col_a);
                    let prev_w = core::mem::replace(&mut self.col_w, wa);
                    let prev_sh = core::mem::replace(&mut self.is_shifted, true);
                    let mut ea_env = BTreeMap::new();
                    let mut ea_lets = Vec::new();
                    let ea_counts = self.uses_count(&[a]);
                    let mut ea = self.expr_rec(a, &ea_counts, &mut ea_env, &mut ea_lets)?;
                    for (id, rhs) in ea_lets.into_iter().rev() {
                        ea = Expr::let_in(id, rhs, ea);
                    }
                    self.col_e = col_b;
                    self.col_w = wb;
                    let mut eb_env = BTreeMap::new();
                    let mut eb_lets = Vec::new();
                    let eb_counts = self.uses_count(&[b]);
                    let mut eb = self.expr_rec(b, &eb_counts, &mut eb_env, &mut eb_lets)?;
                    for (id, rhs) in eb_lets.into_iter().rev() {
                        eb = Expr::let_in(id, rhs, eb);
                    }
                    self.col_e = prev_col;
                    self.col_w = prev_w;
                    self.is_shifted = prev_sh;
                    Expr::sel(is_left, ea, eb)
                }
            }
            Op::Fold(..) | Op::Dot(..) | Op::Custom(..) | Op::Remat(..) => {
                return Err(format!("non-pointwise op {:?} inside fuse_map", node.op));
            }
        };
        let multi = counts.get(&t.0).copied().unwrap_or(0) >= 2;
        let is_trivial = matches!(
            raw,
            Expr::ConstF32(_)
                | Expr::ConstU32(_)
                | Expr::Param(_)
                | Expr::Var(_)
                | Expr::RedVal
                | Expr::BufRowCol(_)
                | Expr::BufElem(_)
        );
        if multi && !is_trivial && !matches!(node.op, Op::Slice(..)) {
            let id = self.let_gen;
            self.let_gen += 1;
            lets.push((id, raw));
            env.insert(t.0, id);
            Ok(Expr::var(id))
        } else {
            Ok(raw)
        }
    }

    fn build_expr(&mut self, root: Tensor, extra_roots: &[Tensor]) -> Result<Expr, String> {
        let mut all = Vec::with_capacity(1 + extra_roots.len());
        all.push(root);
        all.extend_from_slice(extra_roots);
        let counts = self.uses_count(&all);
        let mut env = BTreeMap::new();
        let mut lets = Vec::new();
        let body = self.expr_rec(root, &counts, &mut env, &mut lets)?;
        let mut out = body;
        for (id, rhs) in lets.into_iter().rev() {
            out = Expr::let_in(id, rhs, out);
        }
        Ok(out)
    }
}

const BUF_NAMES: [&str; 12] = [
    "b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "ba", "bb",
];

fn build_bufs(
    g: &Graph,
    inputs: &[Tensor],
    outputs: &[Tensor],
    target: [u32; 2],
    sym: &SymSpec,
    red_out: Option<Tensor>,
) -> Result<Vec<BufParam>, String> {
    let mut bufs = Vec::with_capacity(inputs.len() + outputs.len());
    for (i, &t) in inputs.iter().enumerate() {
        let nm = BUF_NAMES.get(i).copied().unwrap_or("in");
        bufs.push(buf(
            nm,
            g.dtype(t)?,
            shape_for(g.shape(t)?, target, sym, false),
            Access::Read,
        ));
    }
    for (i, &t) in outputs.iter().enumerate() {
        let nm = BUF_NAMES.get(inputs.len() + i).copied().unwrap_or("out");
        let is_red = red_out == Some(t);
        bufs.push(buf(
            nm,
            g.dtype(t)?,
            shape_for(g.shape(t)?, target, sym, is_red),
            Access::Write,
        ));
    }
    Ok(bufs)
}

impl Graph {
    /// Finds the unique `Axis::Cols` `Fold` node reachable from `root`,
    /// stopping at `skip` tensors (such as saved forward reductions).
    pub fn find_fold(&self, root: Tensor, skip: &[Tensor]) -> Result<Tensor, String> {
        let mut seen = BTreeMap::new();
        let mut found = Vec::new();
        let mut stack = vec![root];
        while let Some(t) = stack.pop() {
            if skip.contains(&t) || seen.contains_key(&t.0) {
                continue;
            }
            seen.insert(t.0, true);
            if matches!(self.nodes[t.0].op, Op::Fold(_, Axis::Cols, _)) {
                found.push(t);
                continue;
            }
            for arg in self.node_args(t.0) {
                stack.push(arg);
            }
        }
        if found.len() != 1 {
            return Err(format!("expected 1 row fold node, found {}", found.len()));
        }
        Ok(found[0])
    }

    /// Compiles a pure pointwise (including `Slice`, `Pair`, `Cast`, `Gate`)
    /// subgraph into one single fused [`Pattern::Map`] [`KernelSpec`].
    pub fn fuse_map(
        &self,
        inputs: &[Tensor],
        outputs: &[Tensor],
        sym: SymSpec,
    ) -> Result<KernelSpec, String> {
        self.fuse_mapsub(inputs, outputs, &[], sym)
    }

    /// Compiles a pointwise subgraph with explicit node substitutions (for
    /// example replacing a recomputed reduction node with a saved forward
    /// buffer).
    pub fn fuse_mapsub(
        &self,
        inputs: &[Tensor],
        outputs: &[Tensor],
        subst: &[(Tensor, Tensor)],
        sym: SymSpec,
    ) -> Result<KernelSpec, String> {
        if outputs.is_empty() {
            return Err("fuse_map requires at least one output".into());
        }
        let target = self.shape(outputs[0])?;
        for &o in &outputs[1..] {
            if self.shape(o)? != target {
                return Err("fuse_map outputs must share shape".into());
            }
        }
        let mut in_map = BTreeMap::new();
        for (i, &t) in inputs.iter().enumerate() {
            self.shape(t)?;
            in_map.insert(t.0, i);
        }
        let mut sub_map = BTreeMap::new();
        for &(from, to) in subst {
            let slot = *in_map
                .get(&to.0)
                .ok_or("fuse_mapsub target must be in inputs")?;
            sub_map.insert(from.0, Expr::mat(slot));
        }
        let mut ctx = EmitCtx {
            g: self,
            sym: &sym,
            target,
            in_map,
            subst: sub_map,
            red_id: None,
            col_e: Expr::Col,
            col_w: target[1],
            is_shifted: false,
            let_gen: 0,
        };
        let mut stores = Vec::with_capacity(outputs.len());
        for (i, &o) in outputs.iter().enumerate() {
            let e = ctx.build_expr(o, &[])?;
            stores.push((inputs.len() + i, e));
        }
        let bufs = build_bufs(self, inputs, outputs, target, &sym, None)?;
        let spec = KernelSpec {
            name: sym.name,
            dims: sym.dims,
            bufs,
            scalars: sym.scalars.into_iter().map(sp).collect(),
            schedule: sym.sched,
            pattern: Pattern::Map {
                rows: sym.rows,
                cols: sym.cols,
                stores,
            },
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Compiles a single row-reduction (`Axis::Cols`) with fused pre-map and
    /// optional fused post-reduction stores into one [`Pattern::RowReduce`]
    /// [`KernelSpec`].
    pub fn fuse_red(
        &self,
        inputs: &[Tensor],
        red_out: Tensor,
        post_outs: &[Tensor],
        subst: &[(Tensor, Tensor)],
        sym: SymSpec,
    ) -> Result<KernelSpec, String> {
        let Op::Fold(op, Axis::Cols, src) = self.nodes[red_out.0].op else {
            return Err("fuse_red requires Axis::Cols Fold node".into());
        };
        let target = self.shape(src)?;
        let mut in_map = BTreeMap::new();
        for (i, &t) in inputs.iter().enumerate() {
            self.shape(t)?;
            in_map.insert(t.0, i);
        }
        let mut sub_map = BTreeMap::new();
        for &(from, to) in subst {
            let slot = *in_map
                .get(&to.0)
                .ok_or("fuse_red subst target must be in inputs")?;
            sub_map.insert(from.0, Expr::mat(slot));
        }
        let mut ctx = EmitCtx {
            g: self,
            sym: &sym,
            target,
            in_map,
            subst: sub_map,
            red_id: Some(red_out.0),
            col_e: Expr::Col,
            col_w: target[1],
            is_shifted: false,
            let_gen: 0,
        };
        let map_in = ctx.build_expr(src, &[])?;
        let mut post = Vec::with_capacity(post_outs.len());
        for (i, &po) in post_outs.iter().enumerate() {
            let e = ctx.build_expr(po, &[])?;
            post.push((inputs.len() + 1 + i, e));
        }
        let mut all_outs = Vec::with_capacity(1 + post_outs.len());
        all_outs.push(red_out);
        all_outs.extend_from_slice(post_outs);
        let bufs = build_bufs(self, inputs, &all_outs, target, &sym, Some(red_out))?;
        let spec = KernelSpec {
            name: sym.name,
            dims: sym.dims,
            bufs,
            scalars: sym.scalars.into_iter().map(sp).collect(),
            schedule: sym.sched,
            pattern: Pattern::RowReduce {
                rows: sym.rows,
                cols: sym.cols,
                op,
                map_in,
                out_buf: inputs.len(),
                post,
            },
        };
        spec.validate()?;
        Ok(spec)
    }
}
