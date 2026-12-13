//! Select a memory access for each occurrence of a tensor operand.

use super::graph::{Axis, Graph, Node, Op, Tensor};
use crate::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, buf, ops, sp,
};

const M: Dim = Dim::Sym("m");
const N: Dim = Dim::Sym("n");

pub(super) struct Call {
    pub spec: KernelSpec,
    pub dims: Vec<(&'static str, u32)>,
    pub scalars: Vec<f32>,
    pub inputs: Vec<Tensor>,
}

fn access(shape: [u32; 2], target: [u32; 2]) -> Shape {
    match shape {
        same if same == target => Shape::Mat(M, N),
        [1, 1] => Shape::Scalar,
        [1, _] => Shape::Vec(N),
        _ => Shape::Vec(M),
    }
}

impl Call {
    fn mapped(g: &Graph, node: Node) -> Result<Self, String> {
        let [m, n] = node.size;
        let mut inputs = Vec::new();
        let mut scalars = Vec::new();
        let mut get = |id: Tensor| {
            if let Op::Fill(bits) = g.nodes[id.0].op {
                scalars.push(f32::from_bits(bits));
                return Expr::param(scalars.len() - 1);
            }
            if let Some(slot) = inputs.iter().position(|v| *v == id) {
                return Expr::mat(slot);
            }
            inputs.push(id);
            Expr::mat(inputs.len() - 1)
        };
        let value = match node.op {
            Op::Unary(op, x) => Expr::un(op, get(x)),
            Op::Binary(op, a, b) => Expr::bin(op, get(a), get(b)),
            Op::Gate(p, a, b) => Expr::sel(get(p), get(a), get(b)),
            Op::Expand(x) => get(x),
            Op::Fill(bits) => {
                scalars.push(f32::from_bits(bits));
                Expr::param(0)
            }
            _ => return Err("expected a pointwise operator".into()),
        };
        let mut bufs = Vec::new();
        for (&id, name) in inputs.iter().zip(["x", "y", "z"]) {
            bufs.push(buf(
                name,
                DType::F32,
                access(g.shape(id)?, node.size),
                Access::Read,
            ));
        }
        let dst = bufs.len();
        bufs.push(buf("out", DType::F32, Shape::Mat(M, N), Access::Write));
        let spec = KernelSpec {
            name: "synth",
            dims: vec!["m", "n"],
            bufs,
            scalars: ["p", "q", "r"]
                .into_iter()
                .take(scalars.len())
                .map(sp)
                .collect(),
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: M,
                cols: N,
                stores: vec![(dst, value)],
            },
        };
        Ok(Self {
            spec,
            dims: vec![("m", m), ("n", n)],
            scalars,
            inputs,
        })
    }

    fn fold(op: ReduceOp, axis: Axis, x: Tensor, [m, n]: [u32; 2]) -> Self {
        let (pattern, shape) = match axis {
            Axis::Cols => (
                Pattern::RowReduce {
                    rows: M,
                    cols: N,
                    op,
                    map_in: Expr::mat(0),
                    out_buf: 1,
                    post: vec![],
                },
                Shape::Vec(M),
            ),
            Axis::Rows => (
                Pattern::AxisReduce {
                    outer: Dim::Lit(1),
                    reduce: M,
                    inner: N,
                    ops: vec![op],
                    map_in: vec![Expr::mat(0)],
                    out_bufs: vec![1],
                },
                Shape::Vec(N),
            ),
        };
        let spec = KernelSpec {
            name: "synth",
            dims: vec!["m", "n"],
            bufs: vec![
                buf("x", DType::F32, Shape::Mat(M, N), Access::Read),
                buf("out", DType::F32, shape, Access::Write),
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern,
        };
        Self {
            spec,
            dims: vec![("m", m), ("n", n)],
            scalars: vec![],
            inputs: vec![x],
        }
    }

    pub fn build(g: &Graph, node: Node, schedule: TileSchedule) -> Result<Self, String> {
        match node.op {
            Op::Dot(layout, a, _) => {
                let [m, n] = node.size;
                let (ta, tb) = layout.trans();
                let k = g.shape(a)?[usize::from(!ta)];
                Ok(Self {
                    spec: ops::bgemm(ta, tb, false, schedule),
                    dims: vec![("batch", 1), ("m", m), ("n", n), ("k", k)],
                    scalars: vec![1.],
                    inputs: node.args(),
                })
            }
            Op::Fold(op, axis, x) => Ok(Self::fold(op, axis, x, g.shape(x)?)),
            _ => Self::mapped(g, node),
        }
    }
}
