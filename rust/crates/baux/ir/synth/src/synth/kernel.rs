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
    pub outputs: Vec<Tensor>,
    pub keep_name: bool,
}

fn access(shape: [u32; 2], target: [u32; 2]) -> Shape {
    match shape {
        same if same == target => Shape::Mat(M, N),
        [1, 1] => Shape::Scalar,
        [1, c] if c == target[1] => Shape::Vec(N),
        [1, c] => Shape::Vec(Dim::Lit(c)),
        [r, 1] if r == target[0] => Shape::Vec(M),
        [_, c] => Shape::Mat(M, Dim::Lit(c)),
    }
}

impl Call {
    fn mapped(g: &Graph, out: Tensor, node: Node, schedule: TileSchedule) -> Result<Self, String> {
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
            Op::Cast(_, x) => get(x),
            Op::Binary(op, a, b) => Expr::bin(op, get(a), get(b)),
            Op::Gate(p, a, b) => Expr::sel(get(p), get(a), get(b)),
            Op::Expand(x) => get(x),
            Op::Slice(x, off) => {
                let x_cols = g.shape(x)?[1];
                let slot = inputs.iter().position(|v| *v == x).unwrap_or_else(|| {
                    inputs.push(x);
                    inputs.len() - 1
                });
                let col = if off == 0 {
                    Expr::Col
                } else {
                    Expr::add(Expr::Col, Expr::ConstU32(off))
                };
                Expr::load(slot, Expr::fma(Expr::Row, Expr::ConstU32(x_cols), col))
            }
            Op::Pair(a, b) => {
                let [_, wa] = g.shape(a)?;
                let [_, wb] = g.shape(b)?;
                let is_left = Expr::sub(Expr::c(wa as f32 - 0.5), Expr::Col);
                let col_a = Expr::sel(is_left.clone(), Expr::Col, Expr::ConstU32(0));
                let col_b = Expr::sel(
                    is_left.clone(),
                    Expr::ConstU32(0),
                    Expr::sub(Expr::Col, Expr::ConstU32(wa)),
                );
                let mut load_side = |id: Tensor, w: u32, col: Expr| {
                    if let Op::Fill(bits) = g.nodes[id.0].op {
                        scalars.push(f32::from_bits(bits));
                        return Expr::param(scalars.len() - 1);
                    }
                    let slot = inputs.iter().position(|v| *v == id).unwrap_or_else(|| {
                        inputs.push(id);
                        inputs.len() - 1
                    });
                    let idx = if m == 1 {
                        col
                    } else {
                        Expr::fma(Expr::Row, Expr::ConstU32(w), col)
                    };
                    Expr::load(slot, idx)
                };
                let ea = load_side(a, wa, col_a);
                let eb = load_side(b, wb, col_b);
                Expr::sel(is_left, ea, eb)
            }
            Op::Fill(bits) => {
                scalars.push(f32::from_bits(bits));
                Expr::param(0)
            }
            Op::Param(idx) => {
                return Err(format!("unfused Param({idx}) requires fuse_map/fuse_red"));
            }
            _ => return Err("expected a pointwise operator".into()),
        };
        let mut bufs = Vec::new();
        for (&id, name) in inputs.iter().zip(["x", "y", "z"]) {
            bufs.push(buf(
                name,
                g.dtype(id)?,
                access(g.shape(id)?, node.size),
                Access::Read,
            ));
        }
        let dst = bufs.len();
        bufs.push(buf("out", node.dtype, Shape::Mat(M, N), Access::Write));
        let spec = KernelSpec {
            name: "synth",
            dims: vec!["m", "n"],
            bufs,
            scalars: ["p", "q", "r"]
                .into_iter()
                .take(scalars.len())
                .map(sp)
                .collect(),
            schedule,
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
            outputs: vec![out],
            keep_name: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn fold(
        g: &Graph,
        out: Tensor,
        op: ReduceOp,
        axis: Axis,
        x: Tensor,
        [m, n]: [u32; 2],
        out_dt: DType,
        schedule: TileSchedule,
    ) -> Result<Self, String> {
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
                buf("x", g.dtype(x)?, Shape::Mat(M, N), Access::Read),
                buf("out", out_dt, shape, Access::Write),
            ],
            scalars: vec![],
            schedule,
            pattern,
        };
        Ok(Self {
            spec,
            dims: vec![("m", m), ("n", n)],
            scalars: vec![],
            inputs: vec![x],
            outputs: vec![out],
            keep_name: false,
        })
    }

    pub fn build(
        g: &Graph,
        out: Tensor,
        node: Node,
        schedule: TileSchedule,
    ) -> Result<Self, String> {
        match node.op {
            Op::Dot(layout, a, b) => {
                let [m, n] = node.size;
                let (ta, tb) = layout.trans();
                let k = g.shape(a)?[usize::from(!ta)];
                let da = g.dtype(a)?;
                let db = g.dtype(b)?;
                let mut spec = ops::bgemm(ta, tb, false, schedule);
                if da != DType::F32 || db != DType::F32 || node.dtype != DType::F32 {
                    spec.bufs[0].dtype = da;
                    spec.bufs[1].dtype = db;
                    spec.bufs[2].dtype = node.dtype;
                }
                Ok(Self {
                    spec,
                    dims: vec![("batch", 1), ("m", m), ("n", n), ("k", k)],
                    scalars: vec![1.],
                    inputs: vec![a, b],
                    outputs: vec![out],
                    keep_name: false,
                })
            }
            Op::Fold(op, axis, x) => {
                Self::fold(g, out, op, axis, x, g.shape(x)?, node.dtype, schedule)
            }
            Op::Custom(cid, _) => {
                let c = &g.customs[cid];
                Ok(Self {
                    spec: c.spec.clone(),
                    dims: c.dims.clone(),
                    scalars: c.scalars.clone(),
                    inputs: c.inputs.clone(),
                    outputs: c.outputs.clone(),
                    keep_name: true,
                })
            }
            _ => Self::mapped(g, out, node, schedule),
        }
    }
}
