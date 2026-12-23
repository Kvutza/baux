//! Generic compile-time static reverse-mode autodiff engine ([`AdGraph`]).
//!
//! Models lower forward operations once into any pure-functional IR context
//! `C` (such as `PlanBuilder` or `LowerCtx`) while registering static SSA
//! dataflow edges and typed pullback rules. Calling [`AdGraph::vjp`] performs
//! reverse accumulation with symbolic zeros (`Option<V>`), multi-output
//! primitives, explicit rematerialization boundaries, and automatic fan-out
//! cotangent reduction (`add` / `add_tri`), emitting purely static IR steps
//! with zero runtime tape.

use crate::DType;
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Compile-time SSA variable handle local to an [`AdGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdVar(pub usize);

/// Lowered storage binding and static type metadata for one [`AdVar`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdSlot<V> {
    pub val: V,
    pub shape: [u32; 2],
    pub dtype: DType,
}

/// Minimal backend operations required for static cotangent accumulation and
/// dtype casts during reverse-mode lowering.
pub trait AdOps<C> {
    type Val: Copy + Eq;

    fn add(
        &self,
        ctx: C,
        a: Self::Val,
        b: Self::Val,
        shape: [u32; 2],
        dtype: DType,
    ) -> Result<(C, Self::Val), String>;

    fn add_tri(
        &self,
        ctx: C,
        a: Self::Val,
        b: Self::Val,
        c: Self::Val,
        shape: [u32; 2],
        dtype: DType,
    ) -> Result<(C, Self::Val), String> {
        let (ctx, ab) = self.add(ctx, a, b, shape, dtype)?;
        self.add(ctx, ab, c, shape, dtype)
    }

    fn cast(
        &self,
        ctx: C,
        a: Self::Val,
        shape: [u32; 2],
        from: DType,
        to: DType,
    ) -> Result<(C, Self::Val), String>;
}

/// Static pullback rule emitted during [`AdGraph::vjp`].
///
/// Receives the lowering context `C`, mutable policy/state `P`, and one
/// optional cotangent per primitive output (`None` = symbolic zero), returning
/// the updated context and one optional cotangent per primitive input.
pub type PullFn<C, V, P> =
    Box<dyn FnOnce(C, &mut P, &[Option<V>]) -> Result<(C, Vec<Option<V>>), String>>;

struct AdNode<C, V, P> {
    name: &'static str,
    inputs: Vec<AdVar>,
    outputs: Vec<AdVar>,
    remat: bool,
    pull: PullFn<C, V, P>,
}

/// Pure compile-time static AD DAG parameterized over lowering context `C`,
/// SSA value handle `V`, and pluggable pullback policy/state `P`.
pub struct AdGraph<C, V, P> {
    slots: Vec<AdSlot<V>>,
    nodes: Vec<AdNode<C, V, P>>,
}

impl<C, V: Copy + Eq, P> Default for AdGraph<C, V, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C, V: Copy + Eq, P> AdGraph<C, V, P> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            nodes: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Registers an existing input or parameter handle in the static AD DAG.
    pub fn input(&mut self, val: V, shape: [u32; 2], dtype: DType) -> AdVar {
        let id = AdVar(self.slots.len());
        self.slots.push(AdSlot { val, shape, dtype });
        id
    }

    pub fn val(&self, var: AdVar) -> V {
        self.slots[var.0].val
    }

    pub fn slot(&self, var: AdVar) -> AdSlot<V> {
        self.slots[var.0]
    }

    /// Emits a forward elementwise addition `a + b` and records its exact
    /// fan-out pullback (forwarding the incoming cotangent to both operands).
    pub fn add(
        &mut self,
        ctx: C,
        ops: &impl AdOps<C, Val = V>,
        a: AdVar,
        b: AdVar,
    ) -> Result<(C, AdVar), String> {
        let sa = self.slot(a);
        let sb = self.slot(b);
        if sa.shape != sb.shape || sa.dtype != sb.dtype {
            return Err(format!(
                "ad add mismatch: {:?}/{:?} vs {:?}/{:?}",
                sa.shape, sa.dtype, sb.shape, sb.dtype
            ));
        }
        let (ctx, out_v) = ops.add(ctx, sa.val, sb.val, sa.shape, sa.dtype)?;
        let out = self.custom_one(
            "ad_add",
            vec![a, b],
            (out_v, sa.shape, sa.dtype),
            Box::new(|c, _p, cts| Ok((c, vec![cts[0], cts[0]]))),
        );
        Ok((ctx, out))
    }

    /// Emits a forward precision cast and registers a straight-through
    /// cotangent cast back to the operand's `DType`.
    pub fn cast<O>(&mut self, ctx: C, ops: &O, x: AdVar, to: DType) -> Result<(C, AdVar), String>
    where
        O: AdOps<C, Val = V> + Clone + 'static,
        C: 'static,
        V: 'static,
    {
        let sx = self.slot(x);
        if sx.dtype == to {
            return Ok((ctx, x));
        }
        let (ctx, out_v) = ops.cast(ctx, sx.val, sx.shape, sx.dtype, to)?;
        let ops_bwd = ops.clone();
        let out = self.custom_one(
            "ad_cast",
            vec![x],
            (out_v, sx.shape, to),
            Box::new(move |c, _p, cts| match cts[0] {
                None => Ok((c, vec![None])),
                Some(dy) => {
                    let (c, dx) = ops_bwd.cast(c, dy, sx.shape, to, sx.dtype)?;
                    Ok((c, vec![Some(dx)]))
                }
            }),
        );
        Ok((ctx, out))
    }

    /// Registers a multi-output custom primitive (`custom_vjp`) node.
    pub fn custom(
        &mut self,
        name: &'static str,
        inputs: Vec<AdVar>,
        outputs: Vec<(V, [u32; 2], DType)>,
        pull: PullFn<C, V, P>,
    ) -> Vec<AdVar> {
        let mut out_vars = Vec::with_capacity(outputs.len());
        for (val, shape, dtype) in outputs {
            out_vars.push(self.input(val, shape, dtype));
        }
        self.nodes.push(AdNode {
            name,
            inputs,
            outputs: out_vars.clone(),
            remat: false,
            pull,
        });
        out_vars
    }

    /// Registers a single-output custom primitive (`custom_vjp`) node.
    pub fn custom_one(
        &mut self,
        name: &'static str,
        inputs: Vec<AdVar>,
        out: (V, [u32; 2], DType),
        pull: PullFn<C, V, P>,
    ) -> AdVar {
        self.custom(name, inputs, vec![out], pull)[0]
    }

    /// Registers an explicit rematerialization / checkpoint boundary node.
    pub fn remat(
        &mut self,
        name: &'static str,
        inputs: Vec<AdVar>,
        outputs: Vec<(V, [u32; 2], DType)>,
        pull: PullFn<C, V, P>,
    ) -> Vec<AdVar> {
        let mut out_vars = Vec::with_capacity(outputs.len());
        for (val, shape, dtype) in outputs {
            out_vars.push(self.input(val, shape, dtype));
        }
        self.nodes.push(AdNode {
            name,
            inputs,
            outputs: out_vars.clone(),
            remat: true,
            pull,
        });
        out_vars
    }

    fn reduce_cts(
        mut ctx: C,
        ops: &impl AdOps<C, Val = V>,
        slot: AdSlot<V>,
        mut parts: Vec<V>,
    ) -> Result<(C, Option<V>), String> {
        match parts.len() {
            0 => Ok((ctx, None)),
            1 => Ok((ctx, Some(parts[0]))),
            2 => {
                let (c, sum) = ops.add(ctx, parts[0], parts[1], slot.shape, slot.dtype)?;
                Ok((c, Some(sum)))
            }
            3 => {
                let (c, sum) =
                    ops.add_tri(ctx, parts[0], parts[1], parts[2], slot.shape, slot.dtype)?;
                Ok((c, Some(sum)))
            }
            _ => {
                let mut acc = parts.remove(0);
                let mut idx = 0;
                while idx + 1 < parts.len() {
                    let (c, next) =
                        ops.add_tri(ctx, acc, parts[idx], parts[idx + 1], slot.shape, slot.dtype)?;
                    ctx = c;
                    acc = next;
                    idx += 2;
                }
                if idx < parts.len() {
                    let (c, next) = ops.add(ctx, acc, parts[idx], slot.shape, slot.dtype)?;
                    ctx = c;
                    acc = next;
                }
                Ok((ctx, Some(acc)))
            }
        }
    }

    /// Performs reverse-mode differentiation over the static DAG from `seeds`
    /// back to `wrt`, emitting static backward steps into `ctx`.
    pub fn vjp(
        self,
        mut ctx: C,
        ops: &impl AdOps<C, Val = V>,
        policy: &mut P,
        seeds: &[(AdVar, V)],
        wrt: &[AdVar],
    ) -> Result<(C, Vec<Option<V>>), String> {
        let mut pending: Vec<Vec<V>> = vec![Vec::new(); self.slots.len()];
        for &(var, seed) in seeds {
            if var.0 >= self.slots.len() {
                return Err(format!("ad vjp unknown seed var {}", var.0));
            }
            pending[var.0].push(seed);
        }

        for node in self.nodes.into_iter().rev() {
            let mut out_cts = Vec::with_capacity(node.outputs.len());
            let mut active = false;
            for out_var in &node.outputs {
                let parts = core::mem::take(&mut pending[out_var.0]);
                let (nc, ct) = Self::reduce_cts(ctx, ops, self.slots[out_var.0], parts)?;
                ctx = nc;
                if ct.is_some() {
                    active = true;
                }
                out_cts.push(ct);
            }
            if !active {
                continue;
            }
            let (nc, in_cts) = (node.pull)(ctx, policy, &out_cts).map_err(|e| {
                let tag = if node.remat { "remat" } else { "prim" };
                format!("{tag} {} pullback failed: {e}", node.name)
            })?;
            ctx = nc;
            if in_cts.len() != node.inputs.len() {
                return Err(format!(
                    "prim {} returned {} cotangents for {} inputs",
                    node.name,
                    in_cts.len(),
                    node.inputs.len()
                ));
            }
            for (in_var, ct) in node.inputs.into_iter().zip(in_cts) {
                if let Some(val) = ct {
                    pending[in_var.0].push(val);
                }
            }
        }

        let mut out = Vec::with_capacity(wrt.len());
        for &var in wrt {
            if var.0 >= self.slots.len() {
                return Err(format!("ad vjp unknown wrt var {}", var.0));
            }
            let parts = core::mem::take(&mut pending[var.0]);
            let (nc, ct) = Self::reduce_cts(ctx, ops, self.slots[var.0], parts)?;
            ctx = nc;
            out.push(ct);
        }
        Ok((ctx, out))
    }
}
