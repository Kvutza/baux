//! Shape and dtype checked tensor expressions with pluggable `custom_vjp`
//! primitives and explicit rematerialization boundaries.

use super::super::{BinOp, DType, GemmOp, KernelSpec, ReduceOp, UnOp};
use super::policy::{CustomSpec, CustomVjp};
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use core::fmt;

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
    Param(usize),
    Fill(u32),
    Unary(UnOp, Tensor),
    Cast(DType, Tensor),
    Binary(BinOp, Tensor, Tensor),
    Gate(Tensor, Tensor, Tensor),
    Expand(Tensor),
    Slice(Tensor, u32),
    Pair(Tensor, Tensor),
    Fold(ReduceOp, Axis, Tensor),
    Dot(GemmOp, Tensor, Tensor),
    Custom(usize, usize),
    Remat(usize, usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Node {
    pub op: Op,
    pub size: [u32; 2],
    pub dtype: DType,
    pub scope: u32,
}

pub(super) type RematFn =
    dyn Fn(&mut Graph, &[Tensor]) -> Result<Vec<Tensor>, String> + Send + Sync;

#[derive(Clone)]
pub(super) struct CustomNode {
    pub name: &'static str,
    pub inputs: Vec<Tensor>,
    pub outputs: Vec<Tensor>,
    pub saved: Vec<Tensor>,
    pub spec: KernelSpec,
    pub dims: Vec<(&'static str, u32)>,
    pub scalars: Vec<f32>,
    pub rule: Arc<dyn CustomVjp>,
}

impl fmt::Debug for CustomNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomNode")
            .field("name", &self.name)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("rule", &self.rule.name())
            .finish()
    }
}

#[derive(Clone)]
pub(super) struct RematNode {
    pub inputs: Vec<Tensor>,
    pub fwd_outs: Vec<Tensor>,
    pub outputs: Vec<Tensor>,
    pub build: Arc<RematFn>,
}

impl fmt::Debug for RematNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RematNode")
            .field("inputs", &self.inputs)
            .field("fwd_outs", &self.fwd_outs)
            .field("outputs", &self.outputs)
            .finish()
    }
}

/// An append-only, value-numbered expression DAG over row-major tensors.
/// A scalar has shape `[1, 1]`. Singleton extents broadcast independently.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub(super) nodes: Vec<Node>,
    index: BTreeMap<Node, Tensor>,
    inputs: usize,
    pub(super) scope: u32,
    scope_gen: u32,
    pub(super) customs: Vec<CustomNode>,
    pub(super) remats: Vec<RematNode>,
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

    pub fn dtype(&self, x: Tensor) -> Result<DType, String> {
        self.nodes
            .get(x.0)
            .map(|n| n.dtype)
            .ok_or_else(|| format!("unknown tensor {}", x.0))
    }

    pub(super) fn node_args(&self, idx: usize) -> Vec<Tensor> {
        match self.nodes[idx].op {
            Op::Input(_) | Op::Param(_) | Op::Fill(_) => vec![],
            Op::Unary(_, a)
            | Op::Cast(_, a)
            | Op::Expand(a)
            | Op::Slice(a, _)
            | Op::Fold(_, _, a) => vec![a],
            Op::Binary(_, a, b) | Op::Pair(a, b) | Op::Dot(_, a, b) => vec![a, b],
            Op::Gate(p, a, b) => vec![p, a, b],
            Op::Custom(cid, _) => self.customs[cid].inputs.clone(),
            Op::Remat(rid, oi) => vec![self.remats[rid].fwd_outs[oi]],
        }
    }

    pub(super) fn next_scope(&mut self) -> u32 {
        self.scope_gen = self.scope_gen.saturating_add(1);
        self.scope = self.scope_gen;
        self.scope
    }

    pub(super) fn insert_dt(
        &mut self,
        op: Op,
        size: [u32; 2],
        dtype: DType,
    ) -> Result<Tensor, String> {
        if size.contains(&0) || size[0].checked_mul(size[1]).is_none() {
            return Err(format!("empty or overflowing tensor {size:?}"));
        }
        let node = Node {
            op,
            size,
            dtype,
            scope: self.scope,
        };
        Ok(*self.index.entry(node).or_insert_with(|| {
            let id = Tensor(self.nodes.len());
            self.nodes.push(node);
            id
        }))
    }

    pub(super) fn insert(&mut self, op: Op, size: [u32; 2]) -> Result<Tensor, String> {
        self.insert_dt(op, size, DType::F32)
    }

    pub fn input(&mut self, rows: u32, cols: u32) -> Result<Tensor, String> {
        self.input_dt(rows, cols, DType::F32)
    }

    pub fn input_dt(&mut self, rows: u32, cols: u32, dtype: DType) -> Result<Tensor, String> {
        let id = self.insert_dt(Op::Input(self.inputs), [rows, cols], dtype)?;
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

    pub fn param(&mut self, idx: usize) -> Result<Tensor, String> {
        self.insert(Op::Param(idx), [1, 1])
    }

    pub fn slice(&mut self, x: Tensor, off: u32, width: u32) -> Result<Tensor, String> {
        let [m, n] = self.shape(x)?;
        let end = off
            .checked_add(width)
            .ok_or_else(|| format!("slice overflow off={off} width={width}"))?;
        if width == 0 || end > n {
            return Err(format!("slice [{off}..{end}] out of bounds for cols={n}"));
        }
        if off == 0 && width == n {
            return Ok(x);
        }
        self.insert(Op::Slice(x, off), [m, width])
    }

    pub fn pair(&mut self, a: Tensor, b: Tensor) -> Result<Tensor, String> {
        let [ma, wa] = self.shape(a)?;
        let [mb, wb] = self.shape(b)?;
        if ma != mb {
            return Err(format!("pair row mismatch {ma} vs {mb}"));
        }
        let width = wa
            .checked_add(wb)
            .ok_or_else(|| format!("pair width overflow {wa} + {wb}"))?;
        self.insert(Op::Pair(a, b), [ma, width])
    }

    pub fn cast(&mut self, x: Tensor, dtype: DType) -> Result<Tensor, String> {
        let cur = self.dtype(x)?;
        if cur == dtype {
            return Ok(x);
        }
        self.insert_dt(Op::Cast(dtype, x), self.shape(x)?, dtype)
    }

    pub fn unary(&mut self, op: UnOp, x: Tensor) -> Result<Tensor, String> {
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

    /// Inserts a multi-output opaque primitive with a registered static
    /// `custom_vjp` pullback rule.
    pub fn custom(&mut self, spec: CustomSpec) -> Result<Vec<Tensor>, String> {
        if spec.out_shapes.is_empty() {
            return Err(format!(
                "custom op {} requires at least one output",
                spec.name
            ));
        }
        if spec.out_shapes.len() != spec.out_dtypes.len() {
            return Err(format!(
                "custom op {} shape/dtype output count mismatch",
                spec.name
            ));
        }
        spec.spec.validate()?;
        for &t in &spec.inputs {
            self.shape(t)?;
        }
        for &t in &spec.saved {
            self.shape(t)?;
        }
        let cid = self.customs.len();
        let mut outputs = Vec::with_capacity(spec.out_shapes.len());
        for (oi, (&size, &dt)) in spec.out_shapes.iter().zip(&spec.out_dtypes).enumerate() {
            outputs.push(self.insert_dt(Op::Custom(cid, oi), size, dt)?);
        }
        self.customs.push(CustomNode {
            name: spec.name,
            inputs: spec.inputs,
            outputs: outputs.clone(),
            saved: spec.saved,
            spec: spec.spec,
            dims: spec.dims,
            scalars: spec.scalars,
            rule: spec.rule,
        });
        Ok(outputs)
    }

    /// Marks an explicit activation-checkpoint / rematerialization boundary.
    ///
    /// During forward lowering, intermediates created inside `build` stay local
    /// to the forward region and are released by TLSF once `outputs` are
    /// computed. During reverse-mode VJP, `build` is re-invoked in a fresh
    /// scope at the backward step and differentiated locally back to `inputs`.
    pub fn remat<F>(&mut self, inputs: &[Tensor], build: F) -> Result<Vec<Tensor>, String>
    where
        F: Fn(&mut Graph, &[Tensor]) -> Result<Vec<Tensor>, String> + Send + Sync + 'static,
    {
        for &t in inputs {
            self.shape(t)?;
        }
        let outer = self.scope;
        self.next_scope();
        let fwd_outs = build(self, inputs)?;
        if fwd_outs.is_empty() {
            self.scope = outer;
            return Err("remat region must produce at least one output".into());
        }
        self.scope = outer;
        let rid = self.remats.len();
        let mut outputs = Vec::with_capacity(fwd_outs.len());
        for (oi, &fo) in fwd_outs.iter().enumerate() {
            let size = self.shape(fo)?;
            let dt = self.dtype(fo)?;
            outputs.push(self.insert_dt(Op::Remat(rid, oi), size, dt)?);
        }
        self.remats.push(RematNode {
            inputs: inputs.to_vec(),
            fwd_outs,
            outputs: outputs.clone(),
            build: Arc::new(build),
        });
        Ok(outputs)
    }
}
