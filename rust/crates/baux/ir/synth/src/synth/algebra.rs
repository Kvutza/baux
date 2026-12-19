//! Alternative contraction orders under an explicit numerical contract.
//! The interval recurrence minimizes scalar multiplications as in
//! [[LKB25]](https://doi.org/10.1007/s10878-025-01290-7). It proposes a
//! candidate. Its runtime and rounding must still be measured.

use super::graph::{Graph, Op, Tensor};
use crate::{FpMode, GemmOp};
use alloc::collections::BTreeMap;

/// A real-arithmetic equality over the actual operands and parentheses.
#[derive(Clone, Debug)]
pub struct Certificate {
    pub before: u128,
    pub after: u128,
    inputs: BTreeMap<usize, [u32; 2]>,
    lhs: String,
    rhs: String,
}

/// Rewritten graph with output order and all shared subexpressions retained.
#[derive(Clone, Debug)]
pub struct Reordered {
    pub graph: Graph,
    pub outputs: Vec<Tensor>,
    pub certificates: Vec<Certificate>,
}

impl Reordered {
    /// Replay each changed chain with Lean's kernel using only the checked
    /// association rule. Identifiers are generated solely from numeric IDs.
    pub fn lean(&self) -> String {
        let mut out = String::from(
            "import BauxResearch.Semantics.Synthesis\n\nopen BauxResearch.Semantics.Synthesis\n\n",
        );
        for (i, c) in self.certificates.iter().enumerate() {
            out.push_str(&format!("theorem chain{i}"));
            for (id, [m, n]) in &c.inputs {
                out.push_str(&format!("\n    (x{id} : Mat {m} {n})"));
            }
            out.push_str(&format!(
                " :\n    {} = {} := by\n  simp only [rotate]\n\n",
                c.lhs, c.rhs
            ));
        }
        out
    }
}

#[derive(Clone, Debug)]
struct Chain {
    terms: Vec<Tensor>,
    cost: u128,
    expr: String,
}

fn product(m: u32, k: u32, n: u32) -> u128 {
    u128::from(m) * u128::from(k) * u128::from(n)
}

impl Chain {
    fn single(t: Tensor) -> Self {
        Self {
            terms: vec![t],
            cost: 0,
            expr: format!("x{}", t.0),
        }
    }

    fn concat(mut self, rhs: Self, g: &Graph) -> Self {
        let [m, _] = g.nodes[self.terms[0].0].size;
        let [k, _] = g.nodes[rhs.terms[0].0].size;
        let [_, n] = g.nodes[rhs.terms[rhs.terms.len() - 1].0].size;
        self.cost += rhs.cost + product(m, k, n);
        self.terms.extend(rhs.terms);
        self.expr = format!("({} * {})", self.expr, rhs.expr);
        self
    }

    fn best(&self, g: &Graph) -> (u128, Vec<Vec<usize>>) {
        let count = self.terms.len();
        let mut cost = vec![vec![0u128; count]; count];
        let mut splits = vec![vec![0; count]; count];
        let sizes: Vec<_> = self.terms.iter().map(|t| g.nodes[t.0].size).collect();
        for span in 1..count {
            for i in 0..count - span {
                let j = i + span;
                cost[i][j] = u128::MAX;
                let (m, n) = (sizes[i][0], sizes[j][1]);
                if m.checked_mul(n).is_none() {
                    continue;
                }
                for k in i..j {
                    let sum = cost[i][k]
                        .saturating_add(cost[k + 1][j])
                        .saturating_add(product(m, sizes[k][1], n));
                    if sum < cost[i][j] {
                        cost[i][j] = sum;
                        splits[i][j] = k;
                    }
                }
            }
        }
        (cost[0][count - 1], splits)
    }

    fn rebuild(
        &self,
        g: &mut Graph,
        splits: &[Vec<usize>],
        i: usize,
        j: usize,
    ) -> Result<(Tensor, String), String> {
        if i == j {
            let t = self.terms[i];
            return Ok((t, format!("x{}", t.0)));
        }
        let k = splits[i][j];
        let (a, l) = self.rebuild(g, splits, i, k)?;
        let (b, r) = self.rebuild(g, splits, k + 1, j)?;
        Ok((g.dot(GemmOp::Nn, a, b)?, format!("({l} * {r})")))
    }

    fn extract(self, result: &mut Reordered, original: Tensor) -> Result<Tensor, String> {
        if self.terms.len() < 3 {
            return Ok(original);
        }
        let (after, splits) = self.best(&result.graph);
        if after >= self.cost {
            return Ok(original);
        }
        let (t, rhs) = self.rebuild(&mut result.graph, &splits, 0, self.terms.len() - 1)?;
        let inputs = self
            .terms
            .iter()
            .map(|x| (x.0, result.graph.nodes[x.0].size))
            .collect();
        result.certificates.push(Certificate {
            before: self.cost,
            after,
            inputs,
            lhs: self.expr,
            rhs,
        });
        Ok(t)
    }
}

fn remap(op: Op, ids: &[Tensor]) -> Op {
    let id = |t: Tensor| ids[t.0];
    match op {
        Op::Input(_) | Op::Param(_) | Op::Fill(_) | Op::Custom(_, _) | Op::Remat(_, _) => op,
        Op::Unary(f, x) => Op::Unary(f, id(x)),
        Op::Cast(dt, x) => Op::Cast(dt, id(x)),
        Op::Expand(x) => Op::Expand(id(x)),
        Op::Slice(x, off) => Op::Slice(id(x), off),
        Op::Pair(a, b) => Op::Pair(id(a), id(b)),
        Op::Binary(f, a, b) => Op::Binary(f, id(a), id(b)),
        Op::Gate(p, a, b) => Op::Gate(id(p), id(a), id(b)),
        Op::Fold(f, axis, x) => Op::Fold(f, axis, id(x)),
        Op::Dot(f, a, b) => Op::Dot(f, id(a), id(b)),
    }
}

impl Graph {
    fn counts(&self, outputs: &[Tensor]) -> Result<Vec<usize>, String> {
        let mut uses = vec![0usize; self.nodes.len()];
        for &t in outputs {
            self.shape(t)?;
            uses[t.0] += 1;
        }
        for (i, _) in self.nodes.iter().enumerate().rev() {
            if uses[i] == 0 {
                continue;
            }
            for x in self.node_args(i) {
                uses[x.0] += 1;
            }
        }
        Ok(uses)
    }

    /// Shared products, transposes and requested intermediates end a chain.
    /// The search budget bounds the cubic dynamic program without limiting
    /// the size of the graph. Longer chains are split into bounded regions.
    pub fn reassociate(
        &self,
        outputs: &[Tensor],
        mode: FpMode,
        limit: usize,
    ) -> Result<Reordered, String> {
        let uses = self.counts(outputs)?;
        let mut result = Reordered {
            graph: self.clone(),
            outputs: outputs.to_vec(),
            certificates: vec![],
        };
        if !mode.is_relaxed() || limit < 3 {
            return Ok(result);
        }
        let mut inner = vec![false; self.nodes.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            if uses[i] != 0
                && let Op::Dot(GemmOp::Nn, a, b) = node.op
            {
                for t in [a, b] {
                    inner[t.0] = uses[t.0] == 1;
                }
            }
        }
        let mut ids: Vec<_> = (0..self.nodes.len()).map(Tensor).collect();
        let mut pending = vec![None; self.nodes.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            if uses[i] == 0 {
                continue;
            }
            ids[i] = match node.op {
                Op::Custom(_, _) | Op::Remat(_, _) => Tensor(i),
                _ => result
                    .graph
                    .insert_dt(remap(node.op, &ids), node.size, node.dtype)?,
            };
            if let Op::Dot(GemmOp::Nn, a, b) = node.op {
                let mut take = |x: Tensor| {
                    pending[x.0]
                        .take()
                        .unwrap_or_else(|| Chain::single(ids[x.0]))
                };
                let (mut left, mut right) = (take(a), take(b));
                if left.terms.len() + right.terms.len() > limit {
                    let l = left.extract(&mut result, ids[a.0])?;
                    let r = right.extract(&mut result, ids[b.0])?;
                    ids[i] = result.graph.dot(GemmOp::Nn, l, r)?;
                    (left, right) = (Chain::single(l), Chain::single(r));
                }
                let chain = left.concat(right, &result.graph);
                if inner[i] {
                    pending[i] = Some(chain);
                } else {
                    ids[i] = chain.extract(&mut result, ids[i])?;
                }
            }
        }
        result.outputs = outputs.iter().map(|x| ids[x.0]).collect();
        Ok(result)
    }
}
