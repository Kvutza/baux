//! Reverse accumulation over a tensor program with pluggable pullback
//! policies, multi-output `custom_vjp` primitives, mixed-precision casts, and
//! explicit rematerialization boundaries.
//! See [[BPRS18]](https://www.jmlr.org/papers/v18/17-468.html), §3.2.
//! Cotangents are ordinary graph values and participate in the same search.

use super::super::{BinOp, GemmOp, ReduceOp, UnOp};
use super::graph::{Axis, Graph, Op, Tensor};
use super::policy::{BackpropPolicy, PullPolicy};
use alloc::collections::BTreeMap;
use alloc::sync::Arc;

impl Graph {
    /// Generate the exact vector-Jacobian product of `out` against `seed`
    /// under [`BackpropPolicy`]. Shared operands accumulate every incoming
    /// edge. Max/min reductions split ties evenly. The condition of a select
    /// receives zero cotangent.
    pub fn vjp(
        &mut self,
        out: Tensor,
        seed: Tensor,
        wrt: &[Tensor],
    ) -> Result<Vec<Tensor>, String> {
        self.vjp_with(out, seed, wrt, &BackpropPolicy)
    }

    /// Generate the vector-Jacobian product of `out` against `seed` under a
    /// pluggable [`PullPolicy`] (`BackpropPolicy`, `KaczPolicy`, or
    /// `NaturalPolicy`).
    pub fn vjp_with(
        &mut self,
        out: Tensor,
        seed: Tensor,
        wrt: &[Tensor],
        policy: &dyn PullPolicy,
    ) -> Result<Vec<Tensor>, String> {
        self.vjp_multi(&[(out, seed)], wrt, policy)
    }

    /// Generate the vector-Jacobian product for multiple seeded outputs under
    /// a pluggable [`PullPolicy`].
    pub fn vjp_multi(
        &mut self,
        seeds: &[(Tensor, Tensor)],
        wrt: &[Tensor],
        policy: &dyn PullPolicy,
    ) -> Result<Vec<Tensor>, String> {
        if seeds.is_empty() {
            return Err("vjp requires at least one seeded output".into());
        }
        let mut max_out = 0usize;
        for &(out, seed) in seeds {
            if self.shape(out)? != self.shape(seed)? {
                return Err("cotangent shape does not match output".into());
            }
            max_out = max_out.max(out.0);
        }
        for &x in wrt {
            self.shape(x)?;
        }
        let raw = self.vjp_range(0, max_out, seeds, wrt, policy)?;
        wrt.iter()
            .zip(raw)
            .map(|(&x, g)| match g {
                Some(v) => Ok(v),
                None => self.fill(self.shape(x)?, 0.0),
            })
            .collect()
    }

    fn accum_grad(
        &mut self,
        grads: &mut [Option<Tensor>],
        x: Tensor,
        dx: Tensor,
    ) -> Result<(), String> {
        let dx = self.unbroadcast(dx, x)?;
        grads[x.0] = Some(match grads[x.0] {
            None => dx,
            Some(prev) => self.binary(BinOp::Add, prev, dx)?,
        });
        Ok(())
    }

    fn flush_slices(
        &mut self,
        grads: &mut [Option<Tensor>],
        slices: &mut BTreeMap<usize, Vec<(u32, u32, Tensor)>>,
        idx: usize,
    ) -> Result<(), String> {
        let Some(mut parts) = slices.remove(&idx) else {
            return Ok(());
        };
        let x = Tensor(idx);
        let [m, n] = self.shape(x)?;
        parts.sort_by_key(|p| (p.0, p.1));
        let mut exact = grads[idx].is_none();
        let mut cursor = 0u32;
        for &(off, w, _) in &parts {
            if off != cursor {
                exact = false;
                break;
            }
            cursor = off.saturating_add(w);
        }
        if exact && cursor == n && !parts.is_empty() {
            let mut acc = parts[0].2;
            for &(_, _, g) in &parts[1..] {
                acc = self.pair(acc, g)?;
            }
            grads[idx] = Some(acc);
            return Ok(());
        }
        for (off, w, g) in parts {
            let mut full = g;
            if off > 0 {
                let left = self.fill([m, off], 0.0)?;
                full = self.pair(left, full)?;
            }
            let tail = n.saturating_sub(off.saturating_add(w));
            if tail > 0 {
                let right = self.fill([m, tail], 0.0)?;
                full = self.pair(full, right)?;
            }
            self.accum_grad(grads, x, full)?;
        }
        Ok(())
    }

    fn vjp_range(
        &mut self,
        start_idx: usize,
        end_idx: usize,
        seeds: &[(Tensor, Tensor)],
        wrt: &[Tensor],
        policy: &dyn PullPolicy,
    ) -> Result<Vec<Option<Tensor>>, String> {
        let mut grads = vec![None; self.nodes.len()];
        let mut slices: BTreeMap<usize, Vec<(u32, u32, Tensor)>> = BTreeMap::new();
        for &(out, seed) in seeds {
            self.accum_grad(&mut grads, out, seed)?;
        }
        let mut done_custom = vec![false; self.customs.len()];
        let mut done_remat = vec![false; self.remats.len()];

        for i in (start_idx..=end_idx).rev() {
            self.flush_slices(&mut grads, &mut slices, i)?;
            match self.nodes[i].op {
                Op::Custom(cid, _) => {
                    if done_custom[cid] {
                        continue;
                    }
                    done_custom[cid] = true;
                    let inputs = self.customs[cid].inputs.clone();
                    let outputs = self.customs[cid].outputs.clone();
                    let mut saved = self.customs[cid].saved.clone();
                    if saved.is_empty() {
                        saved.extend_from_slice(&inputs);
                        saved.extend_from_slice(&outputs);
                    }
                    let rule = Arc::clone(&self.customs[cid].rule);
                    let out_cts: Vec<Option<Tensor>> = outputs.iter().map(|t| grads[t.0]).collect();
                    if out_cts.iter().all(Option::is_none) {
                        continue;
                    }
                    let in_cts = rule.pull(self, policy, &saved, &out_cts)?;
                    if in_cts.len() != inputs.len() {
                        return Err(format!(
                            "custom_vjp {} returned {} cotangents for {} inputs",
                            rule.name(),
                            in_cts.len(),
                            inputs.len()
                        ));
                    }
                    for (x, ct) in inputs.into_iter().zip(in_cts) {
                        if let Some(dx) = ct {
                            self.accum_grad(&mut grads, x, dx)?;
                        }
                    }
                }
                Op::Remat(rid, _) => {
                    if done_remat[rid] {
                        continue;
                    }
                    done_remat[rid] = true;
                    let inputs = self.remats[rid].inputs.clone();
                    let outputs = self.remats[rid].outputs.clone();
                    let build = Arc::clone(&self.remats[rid].build);
                    let out_cts: Vec<Option<Tensor>> = outputs.iter().map(|t| grads[t.0]).collect();
                    if out_cts.iter().all(Option::is_none) {
                        continue;
                    }
                    let outer = self.scope;
                    self.next_scope();
                    let remat_start = self.nodes.len();
                    let remat_outs = build(self, &inputs)?;
                    let remat_end = self.nodes.len().saturating_sub(1);
                    self.scope = outer;
                    if remat_outs.len() != outputs.len() {
                        return Err("remat rebuild output count mismatch".into());
                    }
                    let mut sub_seeds = Vec::new();
                    for (ro, ct) in remat_outs.into_iter().zip(out_cts) {
                        if let Some(g) = ct {
                            sub_seeds.push((ro, g));
                        }
                    }
                    let sub_grads =
                        self.vjp_range(remat_start, remat_end, &sub_seeds, &inputs, policy)?;
                    for (x, ct) in inputs.into_iter().zip(sub_grads) {
                        if let Some(dx) = ct {
                            self.accum_grad(&mut grads, x, dx)?;
                        }
                    }
                }
                Op::Slice(x, off) => {
                    let Some(g) = grads[i] else { continue };
                    let w = self.shape(Tensor(i))?[1];
                    slices.entry(x.0).or_default().push((off, w, g));
                }
                _ => {
                    let Some(g) = grads[i] else { continue };
                    let links = self.pull(Tensor(i), g, policy)?;
                    for (x, dx) in links {
                        self.accum_grad(&mut grads, x, dx)?;
                    }
                }
            }
        }
        let keys: Vec<usize> = slices.keys().copied().collect();
        for k in keys {
            self.flush_slices(&mut grads, &mut slices, k)?;
        }
        Ok(wrt.iter().map(|&x| grads[x.0]).collect())
    }

    fn unbroadcast(&mut self, mut g: Tensor, x: Tensor) -> Result<Tensor, String> {
        let [m, n] = self.shape(x)?;
        if m == 1 {
            g = self.reduce(ReduceOp::Sum, Axis::Rows, g)?;
        }
        if n == 1 {
            g = self.reduce(ReduceOp::Sum, Axis::Cols, g)?;
        }
        if self.shape(g)? != [m, n] {
            return Err("cotangent failed to contract to operand shape".into());
        }
        Ok(g)
    }

    pub(super) fn dot_exact(
        &mut self,
        op: GemmOp,
        a: Tensor,
        b: Tensor,
        g: Tensor,
    ) -> Result<(Tensor, Tensor), String> {
        let (ta, tb) = op.trans();
        let ga = if ta {
            self.dot(GemmOp::from_trans(tb, true), b, g)?
        } else {
            self.dot(GemmOp::from_trans(false, !tb), g, b)?
        };
        let gb = if tb {
            self.dot(GemmOp::from_trans(true, ta), g, a)?
        } else {
            self.dot(GemmOp::from_trans(!ta, false), a, g)?
        };
        Ok((ga, gb))
    }

    fn pull(
        &mut self,
        y: Tensor,
        g: Tensor,
        policy: &dyn PullPolicy,
    ) -> Result<Vec<(Tensor, Tensor)>, String> {
        Ok(match self.nodes[y.0].op {
            Op::Input(_)
            | Op::Param(_)
            | Op::Fill(_)
            | Op::Slice(_, _)
            | Op::Custom(_, _)
            | Op::Remat(_, _) => vec![],
            Op::Expand(a) => vec![(a, g)],
            Op::Pair(a, b) => {
                let wa = self.shape(a)?[1];
                let wb = self.shape(b)?[1];
                vec![(a, self.slice(g, 0, wa)?), (b, self.slice(g, wa, wb)?)]
            }
            Op::Cast(_, a) => {
                let target_dt = self.dtype(a)?;
                vec![(a, self.cast(g, target_dt)?)]
            }
            Op::Unary(op, a) => match policy.unary_pull(self, op, a, y, g)? {
                Some(ga) => vec![(a, ga)],
                None => vec![],
            },
            Op::Binary(op, a, b) => {
                let (ga, gb) = self.binary_pull(op, a, b, y, g)?;
                vec![(a, ga), (b, gb)]
            }
            Op::Gate(p, a, b) => {
                let zero = self.scalar(0.)?;
                vec![(a, self.select(p, g, zero)?), (b, self.select(p, zero, g)?)]
            }
            Op::Fold(op, axis, x) => vec![(x, self.fold_pull(op, axis, x, y, g)?)],
            Op::Dot(op, a, b) => {
                let (ga, gb) = policy.dot_pull(self, op, a, b, y, g)?;
                let mut links = Vec::with_capacity(2);
                if let Some(da) = ga {
                    links.push((a, da));
                }
                if let Some(db) = gb {
                    links.push((b, db));
                }
                links
            }
        })
    }

    pub(super) fn unary_exact(
        &mut self,
        op: UnOp,
        x: Tensor,
        y: Tensor,
        g: Tensor,
    ) -> Result<Tensor, String> {
        match op {
            UnOp::Neg => self.unary(UnOp::Neg, g),
            UnOp::Abs => {
                let neg = self.unary(UnOp::Neg, x)?;
                let ng = self.unary(UnOp::Neg, g)?;
                let zero = self.scalar(0.)?;
                let nonpos = self.select(neg, ng, zero)?;
                self.select(x, g, nonpos)
            }
            UnOp::Sqrt => {
                let half = self.scalar(0.5)?;
                let gh = self.binary(BinOp::Mul, g, half)?;
                self.binary(BinOp::Div, gh, y)
            }
            UnOp::Rsqrt => {
                let half = self.scalar(-0.5)?;
                let gy = self.binary(BinOp::Mul, g, y)?;
                let gh = self.binary(BinOp::Mul, gy, half)?;
                self.binary(BinOp::Div, gh, x)
            }
            UnOp::Exp => self.binary(BinOp::Mul, g, y),
            UnOp::Log => self.binary(BinOp::Div, g, x),
            UnOp::Tanh => {
                let yy = self.binary(BinOp::Mul, y, y)?;
                let one = self.scalar(1.)?;
                let d = self.binary(BinOp::Sub, one, yy)?;
                self.binary(BinOp::Mul, g, d)
            }
            // Straight-through precision casts on cotangents.
            UnOp::ToF32 | UnOp::ToF16 => Ok(g),
        }
    }

    fn binary_pull(
        &mut self,
        op: BinOp,
        a: Tensor,
        b: Tensor,
        y: Tensor,
        g: Tensor,
    ) -> Result<(Tensor, Tensor), String> {
        Ok(match op {
            BinOp::Add => (g, g),
            BinOp::Sub => (g, self.unary(UnOp::Neg, g)?),
            BinOp::Mul => (self.binary(op, g, b)?, self.binary(op, g, a)?),
            BinOp::Div => {
                let ga = self.binary(op, g, b)?;
                let ng = self.unary(UnOp::Neg, ga)?;
                (ga, self.binary(BinOp::Mul, ng, y)?)
            }
            BinOp::Max | BinOp::Min => {
                let (l, r) = if op == BinOp::Max { (a, b) } else { (b, a) };
                let pos = self.binary(BinOp::Sub, l, r)?;
                let neg = self.binary(BinOp::Sub, r, l)?;
                let zero = self.scalar(0.)?;
                let half = self.scalar(0.5)?;
                let tie = self.binary(BinOp::Mul, g, half)?;
                let other = self.select(neg, zero, tie)?;
                let ga = self.select(pos, g, other)?;
                (ga, self.binary(BinOp::Sub, g, ga)?)
            }
        })
    }

    fn fold_pull(
        &mut self,
        op: ReduceOp,
        axis: Axis,
        x: Tensor,
        y: Tensor,
        g: Tensor,
    ) -> Result<Tensor, String> {
        if op == ReduceOp::Sum {
            return self.expand(g, self.shape(x)?);
        }
        let gap = if op == ReduceOp::Max {
            self.binary(BinOp::Sub, y, x)?
        } else {
            self.binary(BinOp::Sub, x, y)?
        };
        let zero = self.scalar(0.)?;
        let one = self.scalar(1.)?;
        let mask = self.select(gap, zero, one)?;
        let ties = self.reduce(ReduceOp::Sum, axis, mask)?;
        let share = self.binary(BinOp::Div, g, ties)?;
        self.binary(BinOp::Mul, mask, share)
    }
}
