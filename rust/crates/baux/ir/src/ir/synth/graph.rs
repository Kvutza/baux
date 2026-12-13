//! Shape checked tensor expressions.

use super::super::{BinOp, GemmOp, ReduceOp, UnOp};
use alloc::collections::BTreeMap;

/// An SSA handle local to the graph that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tensor(pub(super) usize);

/// Axis to contract. Both reductions retain a length-one dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Axis {
    Rows,
    Cols,
}

/// Store literals by bits so value numbering distinguishes signed zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Op {
    Input(usize),
    Fill(u32),
    Unary(UnOp, Tensor),
    Binary(BinOp, Tensor, Tensor),
    Gate(Tensor, Tensor, Tensor),
    Expand(Tensor),
    Fold(ReduceOp, Axis, Tensor),
    Dot(GemmOp, Tensor, Tensor),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Node {
    pub op: Op,
    pub size: [u32; 2],
}

impl Node {
    pub fn args(self) -> Vec<Tensor> {
        match self.op {
            Op::Input(_) | Op::Fill(_) => vec![],
            Op::Unary(_, a) | Op::Expand(a) | Op::Fold(_, _, a) => vec![a],
            Op::Binary(_, a, b) | Op::Dot(_, a, b) => vec![a, b],
            Op::Gate(p, a, b) => vec![p, a, b],
        }
    }
}

/// An append-only, value-numbered expression DAG over row-major f32 tensors.
/// A scalar has shape [1,1]. Singleton extents broadcast independently.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub(super) nodes: Vec<Node>,
    index: BTreeMap<Node, Tensor>,
    inputs: usize,
}

fn broadcast(a: [u32; 2], b: [u32; 2]) -> Result<[u32; 2], String> {
    if (0..2).any(|i| a[i] != b[i] && a[i] != 1 && b[i] != 1) {
        return Err(format!("cannot broadcast {a:?} and {b:?}"));
    }
    Ok([a[0].max(b[0]), a[1].max(b[1])])
}

impl Graph {
    pub fn shape(&self, x: Tensor) -> Result<[u32; 2], String> {
        self.nodes
            .get(x.0)
            .map(|n| n.size)
            .ok_or_else(|| format!("unknown tensor {}", x.0))
    }

    pub(super) fn insert(&mut self, op: Op, size: [u32; 2]) -> Result<Tensor, String> {
        if size.contains(&0) || size[0].checked_mul(size[1]).is_none() {
            return Err(format!("empty or overflowing tensor {size:?}"));
        }
        let node = Node { op, size };
        Ok(*self.index.entry(node).or_insert_with(|| {
            let id = Tensor(self.nodes.len());
            self.nodes.push(node);
            id
        }))
    }

    pub fn input(&mut self, rows: u32, cols: u32) -> Result<Tensor, String> {
        let id = self.insert(Op::Input(self.inputs), [rows, cols])?;
        self.inputs += 1;
        Ok(id)
    }

    pub fn fill(&mut self, size: [u32; 2], value: f32) -> Result<Tensor, String> {
        if !value.is_finite() {
            return Err("tensor literals must be finite".into());
        }
        self.insert(Op::Fill(value.to_bits()), size)
    }

    pub fn scalar(&mut self, value: f32) -> Result<Tensor, String> {
        self.fill([1, 1], value)
    }

    pub fn unary(&mut self, op: UnOp, x: Tensor) -> Result<Tensor, String> {
        if op == UnOp::ToF16 {
            return Err("explicit half rounding has no smooth pullback".into());
        }
        self.insert(Op::Unary(op, x), self.shape(x)?)
    }

    pub fn binary(&mut self, op: BinOp, x: Tensor, y: Tensor) -> Result<Tensor, String> {
        let size = broadcast(self.shape(x)?, self.shape(y)?)?;
        self.insert(Op::Binary(op, x, y), size)
    }

    /// Select `yes` where the predicate is positive, `no` elsewhere.
    pub fn select(&mut self, pred: Tensor, yes: Tensor, no: Tensor) -> Result<Tensor, String> {
        let size = broadcast(self.shape(yes)?, self.shape(no)?)?;
        self.insert(Op::Gate(pred, yes, no), broadcast(self.shape(pred)?, size)?)
    }

    pub fn expand(&mut self, x: Tensor, size: [u32; 2]) -> Result<Tensor, String> {
        let input = self.shape(x)?;
        if input == size {
            return Ok(x);
        }
        if broadcast(input, size)? != size {
            return Err(format!("cannot shrink {input:?} to {size:?}"));
        }
        self.insert(Op::Expand(x), size)
    }

    pub fn reduce(&mut self, op: ReduceOp, axis: Axis, x: Tensor) -> Result<Tensor, String> {
        let [m, n] = self.shape(x)?;
        let size = match axis {
            Axis::Rows => [1, n],
            Axis::Cols => [m, 1],
        };
        if size == [m, n] {
            return Ok(x);
        }
        self.insert(Op::Fold(op, axis, x), size)
    }

    pub fn dot(&mut self, op: GemmOp, a: Tensor, b: Tensor) -> Result<Tensor, String> {
        let (ta, tb) = op.trans();
        let (x, y) = (self.shape(a)?, self.shape(b)?);
        if x[usize::from(!ta)] != y[usize::from(tb)] {
            return Err(format!("incompatible contraction {op:?} {x:?} by {y:?}"));
        }
        self.insert(Op::Dot(op, a, b), [x[usize::from(ta)], y[usize::from(!tb)]])
    }
}
