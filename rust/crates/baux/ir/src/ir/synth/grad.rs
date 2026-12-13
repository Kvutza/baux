//! Reverse accumulation over a tensor program.
//! See [[BPRS18]](https://www.jmlr.org/papers/v18/17-468.html), §3.2.
//! Cotangents are ordinary graph values and participate in the same search.

use super::super::{BinOp, GemmOp, ReduceOp, UnOp};
use super::graph::{Axis, Graph, Op, Tensor};

impl Graph {
    /// Generate the vector-Jacobian product of `out` against `seed`. Shared
    /// operands accumulate every incoming edge. Max/min reductions split ties
    /// evenly. The condition of a select receives zero cotangent.
    pub fn vjp(
        &mut self,
        out: Tensor,
        seed: Tensor,
        wrt: &[Tensor],
    ) -> Result<Vec<Tensor>, String> {
        if self.shape(out)? != self.shape(seed)? {
            return Err("cotangent shape does not match output".into());
        }
        for &x in wrt {
            self.shape(x)?;
        }
        let mut grads = vec![None; self.nodes.len()];
        grads[out.0] = Some(seed);
        for i in (0..=out.0).rev() {
            let Some(g) = grads[i] else { continue };
            let links = self.pull(Tensor(i), g)?;
            for (x, dx) in links {
                let dx = self.unbroadcast(dx, x)?;
                grads[x.0] = Some(match grads[x.0] {
                    None => dx,
                    Some(prev) => self.binary(BinOp::Add, prev, dx)?,
                });
            }
        }
        wrt.iter()
            .map(|&x| match grads[x.0] {
                Some(g) => Ok(g),
                None => self.fill(self.shape(x)?, 0.0),
            })
            .collect()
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

    fn pull(&mut self, y: Tensor, g: Tensor) -> Result<Vec<(Tensor, Tensor)>, String> {
        Ok(match self.nodes[y.0].op {
            Op::Input(_) | Op::Fill(_) => vec![],
            Op::Expand(a) => vec![(a, g)],
            Op::Unary(op, a) => vec![(a, self.unary_pull(op, a, y, g)?)],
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
                vec![(a, ga), (b, gb)]
            }
        })
    }

    fn unary_pull(&mut self, op: UnOp, x: Tensor, y: Tensor, g: Tensor) -> Result<Tensor, String> {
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
            UnOp::ToF32 => Ok(g),
            UnOp::ToF16 => Err("cannot differentiate rounding".into()),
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
