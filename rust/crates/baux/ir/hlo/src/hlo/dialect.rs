//! StableHLO dialect: typed operation constructors and the single home for
//! MLIR syntax. Pattern lowerers compose semantic builders (`binary`,
//! `unary`, `gather`, `while_loop`, ...); no textual StableHLO appears
//! outside this module.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::ReduceOp;
use super::emit::{Emit, Res, ident, ty};

/// Elementwise binary operation in the StableHLO dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Binary {
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
    And,
    Or,
}

impl Binary {
    fn text(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
            Self::Divide => "divide",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
            Self::And => "and",
            Self::Or => "or",
        }
    }
}

/// Elementwise unary operation in the StableHLO dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unary {
    Abs,
    Exponential,
    Log,
    Negate,
    Rsqrt,
    Sqrt,
    Tanh,
}

impl Unary {
    fn text(self) -> &'static str {
        match self {
            Self::Abs => "abs",
            Self::Exponential => "exponential",
            Self::Log => "log",
            Self::Negate => "negate",
            Self::Rsqrt => "rsqrt",
            Self::Sqrt => "sqrt",
            Self::Tanh => "tanh",
        }
    }
}

/// Comparison direction in `stablehlo.compare`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CmpDir {
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
}

impl CmpDir {
    fn text(self) -> &'static str {
        match self {
            Self::Eq => "EQ",
            Self::Ge => "GE",
            Self::Gt => "GT",
            Self::Le => "LE",
            Self::Lt => "LT",
        }
    }
}

/// Operand interpretation in `stablehlo.compare`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CmpKind {
    Float,
    Signed,
}

impl CmpKind {
    fn text(self) -> &'static str {
        match self {
            Self::Float => "FLOAT",
            Self::Signed => "SIGNED",
        }
    }
}

/// Typed attributes for one `stablehlo.gather`.
pub(super) struct GatherSpec<'a> {
    pub table: &'a str,
    pub picks: &'a str,
    pub offsets: &'a [u32],
    pub collapsed: &'a [u32],
    pub starts: &'a [u32],
    pub vdim: u32,
    pub slice: &'a [u64],
    pub table_ty: &'a str,
    pub picks_ty: &'a str,
    pub out_ty: &'a str,
}

/// Typed attributes for one add-combining `stablehlo.scatter`.
pub(super) struct ScatterSpec<'a> {
    pub base: &'a str,
    pub picks: &'a str,
    pub updates: &'a str,
    pub window: &'a [u32],
    pub inserted: &'a [u32],
    pub mapped: &'a [u32],
    pub vdim: u32,
    pub base_ty: &'a str,
    pub picks_ty: &'a str,
    pub upd_ty: &'a str,
}

fn dimlist(dims: &[u32]) -> String {
    let parts: Vec<String> = dims.iter().map(|d| format!("{d}")).collect();
    format!("[{}]", parts.join(", "))
}

impl Emit<'_> {
    /// Elementwise binary op with explicit tensor type.
    pub(super) fn binary(&mut self, op: Binary, a: &str, b: &str, t: &str) -> String {
        let name = op.text();
        self.op(&format!("stablehlo.{name} {a}, {b} : {t}"))
    }

    /// Elementwise unary op with explicit tensor type.
    pub(super) fn unary(&mut self, op: Unary, x: &str, t: &str) -> String {
        let name = op.text();
        self.op(&format!("stablehlo.{name} {x} : {t}"))
    }

    /// Dense constant of a fully-specified tensor type.
    pub(super) fn constant(&mut self, text: &str, t: &str) -> String {
        self.op(&format!("stablehlo.constant dense<{text}> : {t}"))
    }

    /// Splat constant `text` to `dims` with element type `elem`.
    pub(super) fn splat(&mut self, text: &str, dims: &[u32], elem: &str) -> String {
        let t = ty(dims, elem);
        self.constant(text, &t)
    }

    /// Identity tensor index along one axis.
    pub(super) fn iota(&mut self, dim: usize, dims: &[u32]) -> String {
        let t = ty(dims, "i32");
        self.op(&format!("stablehlo.iota dim = {dim} : {t}"))
    }

    /// Elementwise type conversion (elided when source and target agree).
    pub(super) fn convert(&mut self, x: &str, dims: &[u32], from: &str, to: &str) -> String {
        if from == to {
            return String::from(x);
        }
        let (a, b) = (ty(dims, from), ty(dims, to));
        self.op(&format!("stablehlo.convert {x} : ({a}) -> {b}"))
    }

    /// Shape-preserving reshape (elided when shapes agree).
    pub(super) fn reshape(&mut self, x: &str, from: &[u32], to: &[u32], elem: &str) -> String {
        if from == to {
            return String::from(x);
        }
        let (a, b) = (ty(from, elem), ty(to, elem));
        self.op(&format!("stablehlo.reshape {x} : ({a}) -> {b}"))
    }

    /// Broadcast mapping input axes `map` to output `dims`.
    pub(super) fn bcast(
        &mut self,
        x: &str,
        map: &[u32],
        from: &[u32],
        to: &[u32],
        elem: &str,
    ) -> String {
        let (a, b) = (ty(from, elem), ty(to, elem));
        let m = dimlist(map);
        self.op(&format!(
            "stablehlo.broadcast_in_dim {x}, dims = {m} : ({a}) -> {b}"
        ))
    }

    /// Comparison producing a same-shape `i1` predicate tensor.
    pub(super) fn cmp(
        &mut self,
        dir: CmpDir,
        a: &str,
        b: &str,
        kind: CmpKind,
        dims: &[u32],
        elem: &str,
    ) -> String {
        let (t, p) = (ty(dims, elem), ty(dims, "i1"));
        self.op(&format!(
            "stablehlo.compare {}, {a}, {b}, {} : ({t}, {t}) -> {p}",
            dir.text(),
            kind.text()
        ))
    }

    /// Ternary select over predicate `pred`.
    pub(super) fn select(&mut self, pred: &str, a: &str, b: &str, pty: &str, vty: &str) -> String {
        self.op(&format!("stablehlo.select {pred}, {a}, {b} : {pty}, {vty}"))
    }

    /// Clamp `x` into `[lo, hi]`.
    pub(super) fn clamp(&mut self, lo: &str, x: &str, hi: &str, t: &str) -> String {
        self.op(&format!("stablehlo.clamp {lo}, {x}, {hi} : {t}"))
    }

    /// 1.0 where `pred` holds, else 0.0 (`select`; i1 `convert` does not
    /// legalize on SPIR-V).
    pub(super) fn flag(&mut self, pred: &str, dims: &[u32]) -> String {
        let (one, zero) = (
            self.splat("1.0", dims, "f32"),
            self.splat("0.0", dims, "f32"),
        );
        let (p, t) = (ty(dims, "i1"), ty(dims, "f32"));
        self.select(pred, &one, &zero, &p, &t)
    }

    /// Concatenate `parts` along `dim`.
    pub(super) fn concat(
        &mut self,
        parts: &[&str],
        dim: usize,
        part_tys: &[&str],
        out_ty: &str,
    ) -> String {
        self.op(&format!(
            "stablehlo.concatenate {}, dim = {dim} : ({}) -> {out_ty}",
            parts.join(", "),
            part_tys.join(", ")
        ))
    }

    /// Reduction over `axis` with the dialect identity seed for `op`.
    pub(super) fn reduce(&mut self, x: &str, dims: &[u32], axis: usize, op: ReduceOp) -> String {
        let name = match op {
            ReduceOp::Sum => "add",
            ReduceOp::Max => "maximum",
            ReduceOp::Min => "minimum",
        };
        let seed = self.splat(ident(op), &[], "f32");
        let kept: Vec<u32> = dims
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != axis)
            .map(|(_, &d)| d)
            .collect();
        let (a, b) = (ty(dims, "f32"), ty(&kept, "f32"));
        self.op(&format!(
            "stablehlo.reduce({x} init: {seed}) applies stablehlo.{name} across dimensions = [{axis}] : ({a}, tensor<f32>) -> {b}"
        ))
    }

    /// Dot/contraction with optional batch dimension.
    pub(super) fn dot(
        &mut self,
        a: &str,
        b: &str,
        batch: bool,
        contract: (usize, usize),
        t: [&str; 3],
    ) -> String {
        let (lc, rc) = contract;
        let lead = if batch {
            "batching_dims = [0] x [0], "
        } else {
            ""
        };
        self.op(&format!(
            "stablehlo.dot_general {a}, {b}, {lead}contracting_dims = [{lc}] x [{rc}] : ({}, {}) -> {}",
            t[0], t[1], t[2]
        ))
    }

    /// Generic gather with typed dimension-number attributes.
    pub(super) fn gather(&mut self, spec: &GatherSpec<'_>) -> String {
        let offsets = dimlist(spec.offsets);
        let collapsed = dimlist(spec.collapsed);
        let starts = dimlist(spec.starts);
        let slice: Vec<String> = spec.slice.iter().map(|d| format!("{d}")).collect();
        let slice = slice.join(", ");
        self.op(&format!(
            "\"stablehlo.gather\"({}, {}) <{{dimension_numbers = #stablehlo.gather<offset_dims = {offsets}, collapsed_slice_dims = {collapsed}, start_index_map = {starts}, index_vector_dim = {}>, slice_sizes = array<i64: {slice}>, indices_are_sorted = false}}> : ({}, {}) -> {}",
            spec.table, spec.picks, spec.vdim, spec.table_ty, spec.picks_ty, spec.out_ty
        ))
    }

    /// Add-combining scatter over `picks`.
    pub(super) fn scatter_add(&mut self, spec: &ScatterSpec<'_>) -> Res<String> {
        let window = dimlist(spec.window);
        let inserted = dimlist(spec.inserted);
        let mapped = dimlist(spec.mapped);
        let vdim = spec.vdim;
        let region = self.region(&["tensor<f32>", "tensor<f32>"], |em, args| {
            let sum = em.binary(Binary::Add, &args[0], &args[1], "tensor<f32>");
            Ok((alloc::vec![sum], alloc::vec![String::from("tensor<f32>")]))
        })?;
        let args = format!("{}, {}, {}", spec.base_ty, spec.picks_ty, spec.upd_ty);
        Ok(self.op(&format!(
            "\"stablehlo.scatter\"({}, {}, {}) <{{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = {window}, inserted_window_dims = {inserted}, scatter_dims_to_operand_dims = {mapped}, index_vector_dim = {vdim}>, indices_are_sorted = false, unique_indices = false}}> ({{\n{region}\n    }}) : ({args}) -> {}",
            spec.base, spec.picks, spec.updates, spec.base_ty
        )))
    }

    /// Stable, descending-by-value `stablehlo.sort` over `dim`, sorting
    /// `(values, indices)` in lockstep. Returns `[values, indices]`.
    pub(super) fn sort_desc(
        &mut self,
        values: &str,
        indices: &str,
        dim: usize,
        val_ty: &str,
        idx_ty: &str,
    ) -> Res<Vec<String>> {
        let region = self.region(
            &["tensor<f32>", "tensor<f32>", "tensor<i32>", "tensor<i32>"],
            |em, a| {
                let pred = em.cmp(CmpDir::Gt, &a[0], &a[1], CmpKind::Float, &[], "f32");
                Ok((alloc::vec![pred], alloc::vec![String::from("tensor<i1>")]))
            },
        )?;
        Ok(self.opn(
            2,
            &format!(
                "\"stablehlo.sort\"({values}, {indices}) ({{\n{region}\n    }}) {{dimension = {dim} : i64, is_stable = true}} : ({val_ty}, {idx_ty}) -> ({val_ty}, {idx_ty})"
            ),
        ))
    }

    /// Dynamic slice update starting at `starts`.
    pub(super) fn update_slice(
        &mut self,
        base: &str,
        update: &str,
        starts: &[&str],
        base_ty: &str,
        update_ty: &str,
        index_ty: &str,
    ) -> String {
        let idx = alloc::vec![index_ty; starts.len()].join(", ");
        self.op(&format!(
            "stablehlo.dynamic_update_slice {base}, {update}, {} : ({base_ty}, {update_ty}, {idx}) -> {base_ty}",
            starts.join(", ")
        ))
    }

    /// Multi-result `stablehlo.while` with pre-rendered cond/body regions.
    pub(super) fn while_loop(
        &mut self,
        inits: &[&str],
        tys: &[&str],
        cond: &str,
        body: &str,
    ) -> Vec<String> {
        let tylist = tys.join(", ");
        let tup = format!("({tylist})");
        self.opn(
            tys.len(),
            &format!(
                "\"stablehlo.while\"({}) ({{\n{cond}\n    }}, {{\n{body}\n    }}) : {tup} -> {tup}",
                inits.join(", ")
            ),
        )
    }

    /// Emits a single-block MLIR region. Block arguments bind to fresh SSA
    /// names handed to `f`, which emits ops via `self` and returns the
    /// `stablehlo.return` operands with their types.
    pub(super) fn region(
        &mut self,
        types: &[&str],
        f: impl FnOnce(&mut Self, &[String]) -> Res<(Vec<String>, Vec<String>)>,
    ) -> Res<String> {
        let names: Vec<String> = types.iter().map(|_| self.fresh()).collect();
        let outer = core::mem::take(&mut self.body);
        let emitted = f(self, &names);
        let inner = core::mem::replace(&mut self.body, outer);
        let (values, ret_types) = emitted?;
        let params: Vec<String> = names
            .iter()
            .zip(types)
            .map(|(name, ty)| format!("{name}: {ty}"))
            .collect();
        let mut out = format!("      ^bb0({}):\n", params.join(", "));
        for line in inner.lines() {
            out.push_str("  ");
            out.push_str(line);
            out.push('\n');
        }
        out.push_str(&format!(
            "      stablehlo.return {} : {}",
            values.join(", "),
            ret_types.join(", ")
        ));
        Ok(out)
    }
}
