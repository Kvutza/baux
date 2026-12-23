//! Pluggable pullback policies and typed `custom_vjp` primitives for static
//! reverse-mode differentiation on [`Graph`].

use super::graph::{Graph, Tensor};
use crate::{DType, GemmOp, KernelSpec, UnOp};
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use core::fmt;

/// Structural credit-assignment mode enforced during static VJP lowering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CreditKind {
    /// Exact reverse-mode backpropagation (`W^T` GEMMs and analytical VJPs).
    #[default]
    Backprop,
    /// `0-W^T` Dual Block Kaczmarz transport via registered dual handles.
    Kacz,
    /// `0-W^T` and `0-deriv` Woodbury Stein-EKI forward-only natural transport.
    Natural,
}

/// Static custom VJP pullback rule for an opaque primitive node.
///
/// Receives saved forward handles and incoming output cotangents (`None`
/// denotes a JAX-style symbolic zero) and emits static backward graph ops
/// returning one optional cotangent per primitive input.
pub trait CustomVjp: Send + Sync {
    fn name(&self) -> &'static str;

    fn pull(
        &self,
        g: &mut Graph,
        policy: &dyn PullPolicy,
        saved: &[Tensor],
        out_cts: &[Option<Tensor>],
    ) -> Result<Vec<Option<Tensor>>, String>;
}

/// Specification of a multi-output opaque primitive node in [`Graph`].
pub struct CustomSpec {
    pub name: &'static str,
    pub inputs: Vec<Tensor>,
    pub out_shapes: Vec<[u32; 2]>,
    pub out_dtypes: Vec<DType>,
    pub spec: KernelSpec,
    pub dims: Vec<(&'static str, u32)>,
    pub scalars: Vec<f32>,
    pub saved: Vec<Tensor>,
    pub rule: Arc<dyn CustomVjp>,
}

impl Clone for CustomSpec {
    fn clone(&self) -> Self {
        Self {
            name: self.name,
            inputs: self.inputs.clone(),
            out_shapes: self.out_shapes.clone(),
            out_dtypes: self.out_dtypes.clone(),
            spec: self.spec.clone(),
            dims: self.dims.clone(),
            scalars: self.scalars.clone(),
            saved: self.saved.clone(),
            rule: Arc::clone(&self.rule),
        }
    }
}

impl fmt::Debug for CustomSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomSpec")
            .field("name", &self.name)
            .field("inputs", &self.inputs)
            .field("out_shapes", &self.out_shapes)
            .field("out_dtypes", &self.out_dtypes)
            .field("rule", &self.rule.name())
            .finish()
    }
}

struct FnVjp<F> {
    name: &'static str,
    func: F,
}

impl<F> CustomVjp for FnVjp<F>
where
    F: Fn(
            &mut Graph,
            &dyn PullPolicy,
            &[Tensor],
            &[Option<Tensor>],
        ) -> Result<Vec<Option<Tensor>>, String>
        + Send
        + Sync,
{
    fn name(&self) -> &'static str {
        self.name
    }

    fn pull(
        &self,
        g: &mut Graph,
        policy: &dyn PullPolicy,
        saved: &[Tensor],
        out_cts: &[Option<Tensor>],
    ) -> Result<Vec<Option<Tensor>>, String> {
        (self.func)(g, policy, saved, out_cts)
    }
}

/// Wraps a pure function as a [`CustomVjp`] pullback rule.
pub fn fn_vjp<F>(name: &'static str, func: F) -> Arc<dyn CustomVjp>
where
    F: Fn(
            &mut Graph,
            &dyn PullPolicy,
            &[Tensor],
            &[Option<Tensor>],
        ) -> Result<Vec<Option<Tensor>>, String>
        + Send
        + Sync
        + 'static,
{
    Arc::new(FnVjp { name, func })
}

/// Pluggable reverse-mode pullback policy parameterized over credit mode.
pub trait PullPolicy {
    fn kind(&self) -> CreditKind;

    fn dot_pull(
        &self,
        g: &mut Graph,
        op: GemmOp,
        a: Tensor,
        b: Tensor,
        y: Tensor,
        dy: Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>), String>;

    fn unary_pull(
        &self,
        g: &mut Graph,
        op: UnOp,
        x: Tensor,
        y: Tensor,
        dy: Tensor,
    ) -> Result<Option<Tensor>, String> {
        Ok(Some(g.unary_exact(op, x, y, dy)?))
    }
}

/// Exact reverse-mode backpropagation (`W^T` GEMMs and analytical pullbacks).
#[derive(Clone, Copy, Debug, Default)]
pub struct BackpropPolicy;

impl PullPolicy for BackpropPolicy {
    fn kind(&self) -> CreditKind {
        CreditKind::Backprop
    }

    fn dot_pull(
        &self,
        g: &mut Graph,
        op: GemmOp,
        a: Tensor,
        b: Tensor,
        _y: Tensor,
        dy: Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>), String> {
        let (ga, gb) = g.dot_exact(op, a, b, dy)?;
        Ok((Some(ga), Some(gb)))
    }
}

/// `0-W^T` Dual Block Kaczmarz pullback policy.
///
/// Emits exact weight gradients `X^T @ dY` while transporting input cotangents
/// exclusively through registered dual handles `V` (never reading `W^T`). Any
/// `Dot` node without a registered dual handle or rule fails fast.
#[derive(Clone, Default)]
pub struct KaczPolicy {
    duals: BTreeMap<Tensor, Tensor>,
    by_op: BTreeMap<Tensor, Tensor>,
    rules: BTreeMap<Tensor, Arc<dyn CustomVjp>>,
}

impl fmt::Debug for KaczPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KaczPolicy")
            .field("duals", &self.duals.len())
            .field("by_op", &self.by_op.len())
            .field("rules", &self.rules.len())
            .finish()
    }
}

impl KaczPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers dual transport matrix `dual` for weight tensor `weight`.
    /// For `Y = X @ W` (`GemmOp::Nn`), `dual` has shape `[out_dim, in_dim]`
    /// and transports `dX = dY @ dual` with zero `W^T` GEMMs.
    pub fn bind_dual(mut self, weight: Tensor, dual: Tensor) -> Self {
        self.duals.insert(weight, dual);
        self
    }

    /// Registers dual transport matrix `dual` for a specific `Dot` output `y`.
    pub fn bind_op(mut self, output: Tensor, dual: Tensor) -> Self {
        self.by_op.insert(output, dual);
        self
    }

    /// Registers a custom `0-W^T` Kaczmarz transport rule for `Dot` output `y`.
    pub fn bind_rule(mut self, output: Tensor, rule: Arc<dyn CustomVjp>) -> Self {
        self.rules.insert(output, rule);
        self
    }
}

impl PullPolicy for KaczPolicy {
    fn kind(&self) -> CreditKind {
        CreditKind::Kacz
    }

    fn dot_pull(
        &self,
        g: &mut Graph,
        op: GemmOp,
        a: Tensor,
        b: Tensor,
        y: Tensor,
        dy: Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>), String> {
        if let Some(rule) = self.rules.get(&y) {
            let cts = rule.pull(g, self, &[a, b, y], &[Some(dy)])?;
            if cts.len() != 2 {
                return Err(format!(
                    "kacz dot rule {} returned {} cotangents, expected 2",
                    rule.name(),
                    cts.len()
                ));
            }
            return Ok((cts[0], cts[1]));
        }
        let dual = self
            .by_op
            .get(&y)
            .copied()
            .or_else(|| self.duals.get(&b).copied())
            .ok_or_else(|| {
                format!(
                    "kacz policy forbids W^T fallback on dot {:?} (weight {:?} has no dual handle)",
                    y, b
                )
            })?;
        let (ta, tb) = op.trans();
        let gb = if tb {
            g.dot(GemmOp::from_trans(true, ta), dy, a)?
        } else {
            g.dot(GemmOp::from_trans(!ta, false), a, dy)?
        };
        let ga = if ta {
            g.dot(GemmOp::Tn, dual, dy)?
        } else {
            g.dot(GemmOp::Nn, dy, dual)?
        };
        Ok((Some(ga), Some(gb)))
    }
}

/// Strictly `0-W^T` and `0-deriv` Woodbury Stein-EKI natural pullback policy.
///
/// Dispatches `Dot` and nonlinear ops exclusively through registered
/// forward-only natural pullback rules; unmapped `Dot` or nonlinear derivative
/// nodes fail fast unless explicitly overridden.
#[derive(Clone, Default)]
pub struct NaturalPolicy {
    dots: BTreeMap<Tensor, Arc<dyn CustomVjp>>,
    unaries: BTreeMap<Tensor, Arc<dyn CustomVjp>>,
}

impl fmt::Debug for NaturalPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NaturalPolicy")
            .field("dots", &self.dots.len())
            .field("unaries", &self.unaries.len())
            .finish()
    }
}

impl NaturalPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a forward-only natural transport rule for `Dot` output `y`.
    pub fn bind_dot(mut self, output: Tensor, rule: Arc<dyn CustomVjp>) -> Self {
        self.dots.insert(output, rule);
        self
    }

    /// Registers a forward-only natural transport rule for unary output `y`.
    pub fn bind_unary(mut self, output: Tensor, rule: Arc<dyn CustomVjp>) -> Self {
        self.unaries.insert(output, rule);
        self
    }
}

impl PullPolicy for NaturalPolicy {
    fn kind(&self) -> CreditKind {
        CreditKind::Natural
    }

    fn dot_pull(
        &self,
        g: &mut Graph,
        _op: GemmOp,
        a: Tensor,
        b: Tensor,
        y: Tensor,
        dy: Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>), String> {
        let rule = self.dots.get(&y).ok_or_else(|| {
            format!(
                "natural policy forbids W^T fallback on dot {:?} (no forward-only rule registered)",
                y
            )
        })?;
        let cts = rule.pull(g, self, &[a, b, y], &[Some(dy)])?;
        if cts.len() != 2 {
            return Err(format!(
                "natural dot rule {} returned {} cotangents, expected 2",
                rule.name(),
                cts.len()
            ));
        }
        Ok((cts[0], cts[1]))
    }

    fn unary_pull(
        &self,
        g: &mut Graph,
        op: UnOp,
        x: Tensor,
        y: Tensor,
        dy: Tensor,
    ) -> Result<Option<Tensor>, String> {
        if let Some(rule) = self.unaries.get(&y) {
            let cts = rule.pull(g, self, &[x, y], &[Some(dy)])?;
            if cts.len() != 1 {
                return Err(format!(
                    "natural unary rule {} returned {} cotangents, expected 1",
                    rule.name(),
                    cts.len()
                ));
            }
            return Ok(cts[0]);
        }
        match op {
            UnOp::Neg => Ok(Some(g.unary(UnOp::Neg, dy)?)),
            UnOp::ToF32 | UnOp::ToF16 => Ok(Some(dy)),
            other => Err(format!(
                "natural policy forbids analytical derivative for {other:?} on {y:?}"
            )),
        }
    }
}
