//! StableHLO MLIR renderer targeting TVM, IREE (`llvm-cpu`, `metal-spirv`), and
//! PJRT/XLA.
//!
//! `emit_hlo` specializes a `KernelSpec` to concrete dimensions and prints one
//! self-contained `module @<name> { func.func @main(...) }`. All five patterns
//! are pure tensor programs (no atomics, no loops over host state):
//!
//! - `Map`: the `Expr` DAG over a `rows x cols` f32 tensor.
//! - `RowReduce`: `stablehlo.reduce` over dim 1, then optional post stores.
//! - `Gemm`: `stablehlo.dot_general` over `[batch, m, n, k]`.
//! - `CsrAccum`: `stablehlo.gather` of source rows, a slot-membership mask
//!   contraction, and `stablehlo.scatter` with an add combiner.
//! - `FlashAttn`: `Q K^T`, optional causal mask, stable softmax, `P V`.
//!
//! Function signature: arguments are every buffer that is not `Access::Write`
//! (in buffer order) followed by every scalar parameter (rank-0 tensors);
//! results are the stored buffers in store order. Buffers are reshaped to the
//! logical shape each pattern needs and converted to f32 for arithmetic.
//!
//! Layout conventions: `CsrAccum` slot `s` covers `rows[off[s] .. off[s] +
//! cnt[s]]`, `src` is `[nrows, width]`, `dst` is `[width, vocab]`. `FlashAttn`
//! tensors are `[heads, seq, head_dim]`; causal masking is bottom-right aligned
//! (`col <= row + seq_kv - seq_q`). `RowReduce` post stores run per element
//! (`rows x cols`, `RedVal` broadcast) when the destination has `rows * cols`
//! elements and per row when it has `rows` elements.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::uop::{BinOp, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, UnOp};

type Res<T> = Result<T, String>;

fn ty(dims: &[u32], elem: &str) -> String {
    let mut s = String::from("tensor<");
    for d in dims {
        s.push_str(&format!("{d}x"));
    }
    s.push_str(elem);
    s.push('>');
    s
}

fn ints(dims: &[u32]) -> String {
    let parts: Vec<String> = dims.iter().map(|d| format!("{d}")).collect();
    format!("[{}]", parts.join(", "))
}

/// MLIR float literal (always has a decimal point; rejects NaN/inf).
fn lit(v: f32) -> Res<String> {
    if !v.is_finite() {
        return Err(format!("non-finite constant {v}"));
    }
    let s = format!("{v:e}");
    Ok(match s.find('e') {
        Some(at) if !s[..at].contains('.') => format!("{}.0{}", &s[..at], &s[at..]),
        _ => s,
    })
}

fn shape_dims(shape: Shape, dims: &[&str], env: &[(&str, u32)]) -> Res<Vec<u32>> {
    Ok(match shape {
        Shape::Scalar => Vec::new(),
        Shape::Vec(n) => alloc::vec![n.resolve_in(dims, env)?],
        Shape::Mat(m, n) => alloc::vec![m.resolve_in(dims, env)?, n.resolve_in(dims, env)?],
        Shape::BatchedMat(b, m, n) => {
            alloc::vec![
                b.resolve_in(dims, env)?,
                m.resolve_in(dims, env)?,
                n.resolve_in(dims, env)?
            ]
        }
    })
}

fn count(dims: &[u32]) -> u64 {
    dims.iter().map(|&d| u64::from(d)).product()
}

/// Shape and optional reduced / accumulator value for elementwise evaluation.
struct Cx {
    dims: Vec<u32>,
    sym_rc: Option<(Dim, Dim)>,
    red: Option<String>,
    acc: Option<String>,
    axis: Option<(u32, u32, u32)>,
}

struct Emit<'a> {
    spec: &'a KernelSpec,
    env: &'a [(&'a str, u32)],
    body: String,
    next: u32,
    bufarg: Vec<Option<usize>>,
    scalarg: Vec<usize>,
    results: Vec<(usize, String, String)>,
    lets: Vec<(u32, String)>,
    let_used: Vec<String>,
}

impl<'a> Emit<'a> {
    fn op(&mut self, rhs: &str) -> String {
        let name = format!("%v{}", self.next);
        self.next += 1;
        self.body.push_str(&format!("    {name} = {rhs}\n"));
        name
    }

    fn bind_let(&mut self, id: u32, val: String) -> String {
        let base = format!("%let_{id}");
        let target = if !self.let_used.contains(&base) {
            base
        } else {
            let mut k = 1u32;
            loop {
                let cand = format!("%let_{id}_{k}");
                if !self.let_used.contains(&cand) {
                    break cand;
                }
                k += 1;
            }
        };
        let needle = format!("    {val} = ");
        if let Some(pos) = self.body.rfind('\n') {
            let start = self.body[..pos].rfind('\n').map_or(0, |p| p + 1);
            if self.body[start..].starts_with(&needle) {
                let repl = format!("    {target} = ");
                self.body.replace_range(start..start + needle.len(), &repl);
                self.let_used.push(target.clone());
                return target;
            }
        }
        val
    }

    fn dim(&self, d: Dim) -> Res<u32> {
        d.resolve_in(&self.spec.dims, self.env)
    }

    fn bufdims(&self, buf: usize) -> Res<Vec<u32>> {
        shape_dims(self.spec.bufs[buf].shape, &self.spec.dims, self.env)
    }

    fn convert(&mut self, x: &str, dims: &[u32], from: &str, to: &str) -> String {
        if from == to {
            return String::from(x);
        }
        let (a, b) = (ty(dims, from), ty(dims, to));
        self.op(&format!("stablehlo.convert {x} : ({a}) -> {b}"))
    }

    fn reshape(&mut self, x: &str, from: &[u32], to: &[u32], elem: &str) -> String {
        if from == to {
            return String::from(x);
        }
        let (a, b) = (ty(from, elem), ty(to, elem));
        self.op(&format!("stablehlo.reshape {x} : ({a}) -> {b}"))
    }

    fn splat(&mut self, text: &str, dims: &[u32], elem: &str) -> String {
        let t = ty(dims, elem);
        self.op(&format!("stablehlo.constant dense<{text}> : {t}"))
    }

    fn iota(&mut self, dim: usize, dims: &[u32]) -> String {
        let t = ty(dims, "i32");
        self.op(&format!("stablehlo.iota dim = {dim} : {t}"))
    }

    fn bcast(&mut self, x: &str, map: &[u32], from: &[u32], to: &[u32], elem: &str) -> String {
        let (a, b) = (ty(from, elem), ty(to, elem));
        let m = ints(map);
        self.op(&format!(
            "stablehlo.broadcast_in_dim {x}, dims = {m} : ({a}) -> {b}"
        ))
    }

    fn cmp(&mut self, dir: &str, a: &str, b: &str, kind: &str, dims: &[u32], elem: &str) -> String {
        let (t, p) = (ty(dims, elem), ty(dims, "i1"));
        self.op(&format!(
            "stablehlo.compare {dir}, {a}, {b}, {kind} : ({t}, {t}) -> {p}"
        ))
    }

    /// 1.0 where `pred` holds, else 0.0 (`select`; i1 `convert` does not
    /// legalize on SPIR-V).
    fn flag(&mut self, pred: &str, dims: &[u32]) -> String {
        let (one, zero) = (
            self.splat("1.0", dims, "f32"),
            self.splat("0.0", dims, "f32"),
        );
        let (p, t) = (ty(dims, "i1"), ty(dims, "f32"));
        self.op(&format!(
            "stablehlo.select {pred}, {one}, {zero} : {p}, {t}"
        ))
    }

    fn arg(&self, buf: usize) -> Res<usize> {
        self.bufarg[buf].ok_or_else(|| {
            format!(
                "{}: buf {} ('{}') is write-only and cannot be read",
                self.spec.name, buf, self.spec.bufs[buf].name
            )
        })
    }

    /// Reads `buf` as a tensor of `dims` with element type `to`.
    fn load(&mut self, buf: usize, dims: &[u32], to: &str) -> Res<String> {
        if buf >= self.spec.bufs.len() {
            return Err(format!("{}: buf {buf} out of range", self.spec.name));
        }
        let have = self.bufdims(buf)?;
        if count(&have) != count(dims) {
            return Err(format!(
                "{}: buf '{}' has {} elems, need {}",
                self.spec.name,
                self.spec.bufs[buf].name,
                count(&have),
                count(dims)
            ));
        }
        let from = self.spec.bufs[buf].dtype.hlo();
        let name = format!("%arg{}", self.arg(buf)?);
        let flat = self.reshape(&name, &have, dims, from);
        Ok(self.convert(&flat, dims, from, to))
    }

    fn loadz(&mut self, buf: usize, dims: &[u32]) -> Res<String> {
        if self.bufarg[buf].is_some() {
            self.load(buf, dims, "f32")
        } else {
            Ok(self.splat("0.0", dims, "f32"))
        }
    }

    /// Records an f32 tensor of `dims` as the function result for `buf`.
    fn store(&mut self, buf: usize, val: &str, dims: &[u32]) -> Res<()> {
        if buf >= self.spec.bufs.len() {
            return Err(format!("{}: store buf {buf} out of range", self.spec.name));
        }
        if self.results.iter().any(|r| r.0 == buf) {
            return Err(format!("{}: buf {buf} stored twice", self.spec.name));
        }
        let want = self.bufdims(buf)?;
        if count(&want) != count(dims) {
            return Err(format!(
                "{}: store to '{}' has {} elems, buffer holds {}",
                self.spec.name,
                self.spec.bufs[buf].name,
                count(dims),
                count(&want)
            ));
        }
        let to = self.spec.bufs[buf].dtype.hlo();
        let cast = self.convert(val, dims, "f32", to);
        let out = self.reshape(&cast, dims, &want, to);
        self.results.push((buf, out, ty(&want, to)));
        Ok(())
    }

    fn scalar(&mut self, idx: usize, dims: &[u32]) -> Res<String> {
        let (Some(&k), Some(p)) = (self.scalarg.get(idx), self.spec.scalars.get(idx)) else {
            return Err(format!(
                "{}: scalar param {idx} out of range",
                self.spec.name
            ));
        };
        let from = p.dtype.hlo();
        let s = self.convert(&format!("%arg{k}"), &[], from, "f32");
        Ok(self.bcast(&s, &[], &[], dims, "f32"))
    }

    fn reduce(&mut self, x: &str, dims: &[u32], axis: usize, op: ReduceOp) -> String {
        let (name, init) = match op {
            ReduceOp::Sum => ("add", "0.0"),
            ReduceOp::Max => ("maximum", "0xFF800000"),
            ReduceOp::Min => ("minimum", "0x7F800000"),
        };
        let seed = self.splat(init, &[], "f32");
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

    fn dot(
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

    fn expr(&mut self, e: &Expr, cx: &Cx) -> Res<String> {
        let dims = cx.dims.clone();
        let t = ty(&dims, "f32");
        let rank2 = dims.len() == 2;
        Ok(match e {
            Expr::BufElem(i) => self.load(*i, &dims, "f32")?,
            Expr::BufRowCol(i) => {
                if !rank2 {
                    return Err(format!("{}: BufRowCol needs a 2-D context", self.spec.name));
                }
                let have = self.bufdims(*i)?;
                if have.is_empty() {
                    let s = self.load(*i, &[], "f32")?;
                    self.bcast(&s, &[], &[], &dims, "f32")
                } else if have.len() == 1 {
                    let by_col = match (self.spec.bufs[*i].shape, cx.sym_rc) {
                        (Shape::Vec(d), Some((r_sym, c_sym)))
                            if d.same_in(r_sym, &self.spec.dims)
                                && !d.same_in(c_sym, &self.spec.dims) =>
                        {
                            false
                        }
                        (Shape::Vec(d), Some((_, c_sym))) if d.same_in(c_sym, &self.spec.dims) => {
                            true
                        }
                        _ => have[0] == dims[1] && have[0] != dims[0],
                    };
                    if by_col && have[0] == dims[1] {
                        let v = self.load(*i, &[dims[1]], "f32")?;
                        self.bcast(&v, &[1], &[dims[1]], &dims, "f32")
                    } else if have[0] == dims[0] {
                        let v = self.load(*i, &[dims[0]], "f32")?;
                        self.bcast(&v, &[0], &[dims[0]], &dims, "f32")
                    } else if have[0] == dims[1] {
                        let v = self.load(*i, &[dims[1]], "f32")?;
                        self.bcast(&v, &[1], &[dims[1]], &dims, "f32")
                    } else {
                        self.load(*i, &dims, "f32")?
                    }
                } else {
                    self.load(*i, &dims, "f32")?
                }
            }
            Expr::Load(i, idx) => {
                let n = u32::try_from(count(&self.bufdims(*i)?))
                    .map_err(|_| format!("{}: load buf {i} too large", self.spec.name))?;
                let table = self.load(*i, &[n], "f32")?;
                let idx_f = self.expr(idx, cx)?;
                let idx_i = self.convert(&idx_f, &dims, "f32", "i32");
                let mut pd = dims.clone();
                pd.push(1);
                let picks = self.reshape(&idx_i, &dims, &pd, "i32");
                let (tt, tp, tg) = (ty(&[n], "f32"), ty(&pd, "i32"), ty(&dims, "f32"));
                let ivd = dims.len();
                self.op(&format!(
                    "\"stablehlo.gather\"({table}, {picks}) <{{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = {ivd}>, slice_sizes = array<i64: 1>, indices_are_sorted = false}}> : ({tt}, {tp}) -> {tg}"
                ))
            }
            Expr::Param(i) => self.scalar(*i, &dims)?,
            Expr::Dim(d) => {
                let v = self.dim(*d)?;
                self.splat(&lit(v as f32)?, &dims, "f32")
            }
            Expr::RedVal => cx
                .red
                .clone()
                .ok_or_else(|| format!("{}: RedVal outside post store", self.spec.name))?,
            Expr::Acc => cx
                .acc
                .clone()
                .ok_or_else(|| format!("{}: Acc outside Gemm epilogue", self.spec.name))?,
            Expr::ConstF32(v) => self.splat(&lit(*v)?, &dims, "f32"),
            Expr::ConstU32(v) => self.splat(&lit(*v as f32)?, &dims, "f32"),
            Expr::Row if cx.axis.is_some() => {
                let (_, _, inn) = cx.axis.unwrap();
                let o = self.iota(0, &dims);
                let j = self.iota(2, &dims);
                let (o, j) = (
                    self.convert(&o, &dims, "i32", "f32"),
                    self.convert(&j, &dims, "i32", "f32"),
                );
                let w = self.splat(&lit(inn as f32)?, &dims, "f32");
                let base = self.op(&format!("stablehlo.multiply {o}, {w} : {t}"));
                self.op(&format!("stablehlo.add {base}, {j} : {t}"))
            }
            Expr::Col if cx.axis.is_some() => {
                let i = self.iota(1, &dims);
                self.convert(&i, &dims, "i32", "f32")
            }
            Expr::Idx if cx.axis.is_some() => {
                let (_, red_n, inn) = cx.axis.unwrap();
                let (o, r, j) = (
                    self.iota(0, &dims),
                    self.iota(1, &dims),
                    self.iota(2, &dims),
                );
                let (o, r, j) = (
                    self.convert(&o, &dims, "i32", "f32"),
                    self.convert(&r, &dims, "i32", "f32"),
                    self.convert(&j, &dims, "i32", "f32"),
                );
                let rw = self.splat(&lit(red_n as f32)?, &dims, "f32");
                let iw = self.splat(&lit(inn as f32)?, &dims, "f32");
                let or = self.op(&format!("stablehlo.multiply {o}, {rw} : {t}"));
                let orr = self.op(&format!("stablehlo.add {or}, {r} : {t}"));
                let base = self.op(&format!("stablehlo.multiply {orr}, {iw} : {t}"));
                self.op(&format!("stablehlo.add {base}, {j} : {t}"))
            }
            Expr::Row | Expr::Idx if !rank2 => {
                let i = self.iota(0, &dims);
                self.convert(&i, &dims, "i32", "f32")
            }
            Expr::Row => {
                let i = self.iota(0, &dims);
                self.convert(&i, &dims, "i32", "f32")
            }
            Expr::Col => {
                if !rank2 {
                    return Err(format!("{}: Col needs a 2-D context", self.spec.name));
                }
                let i = self.iota(1, &dims);
                self.convert(&i, &dims, "i32", "f32")
            }
            Expr::Idx => {
                let (r, c) = (self.iota(0, &dims), self.iota(1, &dims));
                let (r, c) = (
                    self.convert(&r, &dims, "i32", "f32"),
                    self.convert(&c, &dims, "i32", "f32"),
                );
                let width = self.splat(&lit(dims[1] as f32)?, &dims, "f32");
                let base = self.op(&format!("stablehlo.multiply {r}, {width} : {t}"));
                self.op(&format!("stablehlo.add {base}, {c} : {t}"))
            }
            Expr::IsDiag => {
                if !rank2 {
                    return Err(format!("{}: IsDiag needs a 2-D context", self.spec.name));
                }
                let (r, c) = (self.iota(0, &dims), self.iota(1, &dims));
                let hit = self.cmp("EQ", &r, &c, "SIGNED", &dims, "i32");
                self.flag(&hit, &dims)
            }
            Expr::Un(op, x) => {
                let x = self.expr(x, cx)?;
                let name = match op {
                    UnOp::Neg => "negate",
                    UnOp::Abs => "abs",
                    UnOp::Sqrt => "sqrt",
                    UnOp::Rsqrt => "rsqrt",
                    UnOp::Exp => "exponential",
                    UnOp::Log => "log",
                    UnOp::Tanh => "tanh",
                    UnOp::ToF32 => return Ok(x),
                    UnOp::ToF16 => {
                        let h = self.convert(&x, &dims, "f32", "f16");
                        return Ok(self.convert(&h, &dims, "f16", "f32"));
                    }
                };
                self.op(&format!("stablehlo.{name} {x} : {t}"))
            }
            Expr::Bin(op, a, b) => {
                let (a, b) = (self.expr(a, cx)?, self.expr(b, cx)?);
                let name = match op {
                    BinOp::Add => "add",
                    BinOp::Sub => "subtract",
                    BinOp::Mul => "multiply",
                    BinOp::Div => "divide",
                    BinOp::Max => "maximum",
                    BinOp::Min => "minimum",
                };
                self.op(&format!("stablehlo.{name} {a}, {b} : {t}"))
            }
            Expr::Fma(a, b, c) => {
                let (a, b, c) = (self.expr(a, cx)?, self.expr(b, cx)?, self.expr(c, cx)?);
                let prod = self.op(&format!("stablehlo.multiply {a}, {b} : {t}"));
                self.op(&format!("stablehlo.add {prod}, {c} : {t}"))
            }
            Expr::Select(c, a, b) => {
                let (c, a, b) = (self.expr(c, cx)?, self.expr(a, cx)?, self.expr(b, cx)?);
                let zero = self.splat("0.0", &dims, "f32");
                let hit = self.cmp("GT", &c, &zero, "FLOAT", &dims, "f32");
                let p = ty(&dims, "i1");
                self.op(&format!("stablehlo.select {hit}, {a}, {b} : {p}, {t}"))
            }
            Expr::Let(id, rhs, body) => {
                let raw = self.expr(rhs, cx)?;
                let bound = self.bind_let(*id, raw);
                self.lets.push((*id, bound));
                let out = self.expr(body, cx);
                self.lets.pop();
                out?
            }
            Expr::Var(id) => self
                .lets
                .iter()
                .rev()
                .find(|(k, _)| *k == *id)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| format!("{}: unbound Expr::Var({id})", self.spec.name))?,
        })
    }

    fn map(&mut self, rows: Dim, cols: Dim, stores: &[(usize, Expr)]) -> Res<()> {
        let dims = alloc::vec![self.dim(rows)?, self.dim(cols)?];
        let cx = Cx {
            dims: dims.clone(),
            sym_rc: Some((rows, cols)),
            red: None,
            acc: None,
            axis: None,
        };
        let mut vals = alloc::vec::Vec::with_capacity(stores.len());
        for (buf, e) in stores {
            vals.push((*buf, self.expr(e, &cx)?));
        }
        for (buf, v) in vals {
            self.store(buf, &v, &dims)?;
        }
        Ok(())
    }

    fn row_reduce(
        &mut self,
        (rows, cols): (Dim, Dim),
        op: ReduceOp,
        map_in: &Expr,
        out_buf: usize,
        post: &[(usize, Expr)],
    ) -> Res<()> {
        let (r, c) = (self.dim(rows)?, self.dim(cols)?);
        let full = alloc::vec![r, c];
        let cx = Cx {
            dims: full.clone(),
            sym_rc: Some((rows, cols)),
            red: None,
            acc: None,
            axis: None,
        };
        let x = self.expr(map_in, &cx)?;
        let red = self.reduce(&x, &full, 1, op);
        self.store(out_buf, &red, &[r])?;
        let mut wide: Option<String> = None;
        for (buf, e) in post {
            let is_col = match self.spec.bufs[*buf].shape {
                Shape::Mat(..) | Shape::BatchedMat(..) => true,
                Shape::Vec(d) => {
                    d.same_in(cols, &self.spec.dims) && !d.same_in(rows, &self.spec.dims)
                }
                Shape::Scalar => false,
            };
            let elems = count(&self.bufdims(*buf)?);
            let (dims, sym_rc, red) = if is_col && elems == u64::from(r) * u64::from(c) {
                let b = match &wide {
                    Some(b) => b.clone(),
                    None => {
                        let b = self.bcast(&red, &[0], &[r], &full, "f32");
                        wide = Some(b.clone());
                        b
                    }
                };
                (full.clone(), Some((rows, cols)), b)
            } else if !is_col && elems == u64::from(r) {
                (alloc::vec![r], None, red.clone())
            } else if elems == u64::from(r) * u64::from(c) {
                let b = match &wide {
                    Some(b) => b.clone(),
                    None => {
                        let b = self.bcast(&red, &[0], &[r], &full, "f32");
                        wide = Some(b.clone());
                        b
                    }
                };
                (full.clone(), Some((rows, cols)), b)
            } else if elems == u64::from(r) {
                (alloc::vec![r], None, red.clone())
            } else {
                return Err(format!(
                    "{}: post store buf {buf} has {elems} elems, need rows*cols or rows",
                    self.spec.name
                ));
            };
            let v = self.expr(
                e,
                &Cx {
                    dims: dims.clone(),
                    sym_rc,
                    red: Some(red),
                    acc: None,
                    axis: None,
                },
            )?;
            self.store(*buf, &v, &dims)?;
        }
        Ok(())
    }

    fn axis_reduce(
        &mut self,
        sizes: [Dim; 3],
        ops: &[ReduceOp],
        map_in: &[Expr],
        out_bufs: &[usize],
    ) -> Res<()> {
        let [outer, reduce, inner] = sizes;
        let (o, r, j) = (self.dim(outer)?, self.dim(reduce)?, self.dim(inner)?);
        let full = alloc::vec![o, r, j];
        let cx = Cx {
            dims: full.clone(),
            sym_rc: None,
            red: None,
            acc: None,
            axis: Some((o, r, j)),
        };
        for ((op, e), dst) in ops.iter().zip(map_in).zip(out_bufs) {
            let x = self.expr(e, &cx)?;
            let red = self.reduce(&x, &full, 1, *op);
            self.store(*dst, &red, &[o, j])?;
        }
        Ok(())
    }

    fn topk(&mut self, sizes: [Dim; 3], largest: bool, bufs: [usize; 3]) -> Res<()> {
        let [rows, cols, k_dim] = sizes;
        let [in_buf, val_buf, idx_buf] = bufs;
        let (r, c, kk) = (self.dim(rows)?, self.dim(cols)?, self.dim(k_dim)?);
        if kk > c {
            return Err(format!("{}: topk k ({kk}) > cols ({c})", self.spec.name));
        }
        let x = self.load(in_buf, &[r, c], "f32")?;
        let xt = ty(&[r, c], "f32");
        // StableHLO `top_k` is largest-only; smallest-k negates first (the
        // JAX reference trick), preserving stable index tie-breaking.
        let src = if largest {
            x.clone()
        } else {
            self.op(&format!("stablehlo.negate {x} : {xt}"))
        };
        let (vt, it) = (ty(&[r, kk], "f32"), ty(&[r, kk], "i32"));
        let tup = self.op(&format!(
            "\"stablehlo.top_k\"({src}) {{k = {kk}}} : ({xt}) -> ({vt}, {it})"
        ));
        let vals = self.op(&format!(
            "stablehlo.get_tuple_element {tup}[0] : ({vt}, {it}) -> {vt}"
        ));
        let idx_raw = self.op(&format!(
            "stablehlo.get_tuple_element {tup}[1] : ({vt}, {it}) -> {it}"
        ));
        let idx = self.convert(&idx_raw, &[r, kk], "i32", "f32");
        self.store(val_buf, &vals, &[r, kk])?;
        self.store(idx_buf, &idx, &[r, kk])?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        sizes: [Dim; 4],
        flags: [bool; 3],
        bufs: [usize; 3],
        alpha: Option<usize>,
        epilogue: Option<&Expr>,
    ) -> Res<()> {
        let [m_dim, n_dim, k_dim, batch] = sizes;
        let [trans_a, trans_b, accum] = flags;
        let [a_buf, b_buf, c_buf] = bufs;
        let (m, n, k, bt) = (
            self.dim(m_dim)?,
            self.dim(n_dim)?,
            self.dim(k_dim)?,
            self.dim(batch)?,
        );
        let adims = if trans_a { [bt, k, m] } else { [bt, m, k] };
        let bdims = if trans_b { [bt, n, k] } else { [bt, k, n] };
        let cdims = [bt, m, n];
        let a = if matches!(self.spec.bufs[a_buf].shape, Shape::BatchedMat(..)) || bt == 1 {
            self.load(a_buf, &adims, "f32")?
        } else {
            let a2 = [adims[1], adims[2]];
            let v = self.load(a_buf, &a2, "f32")?;
            self.bcast(&v, &[1, 2], &a2, &adims, "f32")
        };
        let b = if matches!(self.spec.bufs[b_buf].shape, Shape::BatchedMat(..)) || bt == 1 {
            self.load(b_buf, &bdims, "f32")?
        } else {
            let b2 = [bdims[1], bdims[2]];
            let v = self.load(b_buf, &b2, "f32")?;
            self.bcast(&v, &[1, 2], &b2, &bdims, "f32")
        };
        let (lc, rc) = (if trans_a { 1 } else { 2 }, if trans_b { 2 } else { 1 });
        let tys = [ty(&adims, "f32"), ty(&bdims, "f32"), ty(&cdims, "f32")];
        let mut acc = self.dot(&a, &b, true, (lc, rc), [&tys[0], &tys[1], &tys[2]]);
        if let Some(p) = alpha {
            let s = self.scalar(p, &cdims)?;
            acc = self.op(&format!("stablehlo.multiply {acc}, {s} : {}", tys[2]));
        }
        if accum {
            let c = self.load(c_buf, &cdims, "f32")?;
            acc = self.op(&format!("stablehlo.add {acc}, {c} : {}", tys[2]));
        }
        if let Some(ep) = epilogue {
            acc = if bt == 1 {
                let acc2 = self.reshape(&acc, &cdims, &[m, n], "f32");
                let cx = Cx {
                    dims: alloc::vec![m, n],
                    sym_rc: Some((m_dim, n_dim)),
                    red: None,
                    acc: Some(acc2),
                    axis: None,
                };
                let out2 = self.expr(ep, &cx)?;
                self.reshape(&out2, &[m, n], &cdims, "f32")
            } else {
                let cx = Cx {
                    dims: cdims.to_vec(),
                    sym_rc: None,
                    red: None,
                    acc: Some(acc),
                    axis: None,
                };
                self.expr(ep, &cx)?
            };
        }
        self.store(c_buf, &acc, &cdims)
    }

    fn csr(&mut self, sizes: [Dim; 3], bufs: [usize; 6], scale: usize) -> Res<()> {
        let [slots, width, vocab] = sizes;
        let [dst, uniq, src, off, cnt, rows] = bufs;
        let (s, w, v) = (self.dim(slots)?, self.dim(width)?, self.dim(vocab)?);
        if w == 0 {
            return Err(format!("{}: width must be nonzero", self.spec.name));
        }
        let p = u32::try_from(count(&self.bufdims(rows)?)).map_err(|_| "rows too long")?;
        let have = count(&self.bufdims(src)?);
        if have % u64::from(w) != 0 {
            return Err(format!(
                "{}: src elems {have} not a multiple of width {w}",
                self.spec.name
            ));
        }
        let nr = u32::try_from(have / u64::from(w)).map_err(|_| "src too long")?;

        let table = self.load(src, &[nr, w], "f32")?;
        let picks = self.load(rows, &[p, 1], "i32")?;
        let slot = self.load(uniq, &[s, 1], "i32")?;
        let first = self.load(off, &[s], "i32")?;
        let count_s = self.load(cnt, &[s], "i32")?;
        let sp = [s, p];
        let last = self.op(&format!(
            "stablehlo.add {first}, {count_s} : {}",
            ty(&[s], "i32")
        ));
        let lo = self.bcast(&first, &[0], &[s], &sp, "i32");
        let hi = self.bcast(&last, &[0], &[s], &sp, "i32");
        let at = self.iota(1, &sp);
        let ge = self.cmp("GE", &at, &lo, "SIGNED", &sp, "i32");
        let lt = self.cmp("LT", &at, &hi, "SIGNED", &sp, "i32");
        let inside = self.op(&format!("stablehlo.and {ge}, {lt} : {}", ty(&sp, "i1")));
        let mask = self.flag(&inside, &sp);
        let (tt, tp, tg) = (ty(&[nr, w], "f32"), ty(&[p, 1], "i32"), ty(&[p, w], "f32"));
        let got = self.op(&format!(
            "\"stablehlo.gather\"({table}, {picks}) <{{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, {w}>, indices_are_sorted = false}}> : ({tt}, {tp}) -> {tg}"
        ));
        let (tm, tw) = (ty(&sp, "f32"), ty(&[s, w], "f32"));
        let sums = self.dot(&mask, &got, false, (1, 0), [&tm, &tg, &tw]);
        let k = self.scalar(scale, &[s, w])?;
        let upd = self.op(&format!("stablehlo.multiply {sums}, {k} : {tw}"));
        let base = self.loadz(dst, &[w, v])?;
        let (td, ts) = (ty(&[w, v], "f32"), ty(&[s, 1], "i32"));
        let out = self.op(&format!(
            "\"stablehlo.scatter\"({base}, {slot}, {upd}) <{{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [1], scatter_dims_to_operand_dims = [1], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}}> ({{\n    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):\n      %sum = stablehlo.add %lhs, %rhs : tensor<f32>\n      stablehlo.return %sum : tensor<f32>\n    }}) : ({td}, {ts}, {tw}) -> {td}"
        ));
        self.store(dst, &out, &[w, v])
    }

    fn flash(&mut self, sizes: [Dim; 4], causal: bool, bufs: [usize; 4]) -> Res<()> {
        let [seq_q, seq_kv, heads, head_dim] = sizes;
        let [q_buf, k_buf, v_buf, out_buf] = bufs;
        let (sq, sk) = (self.dim(seq_q)?, self.dim(seq_kv)?);
        let (h, d) = (self.dim(heads)?, self.dim(head_dim)?);
        let (qd, kd, sd, od) = ([h, sq, d], [h, sk, d], [h, sq, sk], [h, sq, d]);
        let q = self.load(q_buf, &qd, "f32")?;
        let k = self.load(k_buf, &kd, "f32")?;
        let v = self.load(v_buf, &kd, "f32")?;
        let (tq, tk, ts, to) = (
            ty(&qd, "f32"),
            ty(&kd, "f32"),
            ty(&sd, "f32"),
            ty(&od, "f32"),
        );
        let raw = self.dot(&q, &k, true, (2, 2), [&tq, &tk, &ts]);
        let inv = if !self.spec.scalars.is_empty() {
            self.scalar(0, &sd)?
        } else {
            let dd = self.splat(&lit(d as f32)?, &[], "f32");
            let r = self.op(&format!("stablehlo.rsqrt {dd} : tensor<f32>"));
            self.bcast(&r, &[], &[], &sd, "f32")
        };
        let mut score = self.op(&format!("stablehlo.multiply {raw}, {inv} : {ts}"));
        if causal {
            let row = self.iota(1, &sd);
            let col = self.iota(2, &sd);
            let shift = i64::from(sk) - i64::from(sq);
            let off = self.splat(&format!("{shift}"), &sd, "i32");
            let limit = self.op(&format!("stablehlo.add {row}, {off} : {}", ty(&sd, "i32")));
            let keep = self.cmp("LE", &col, &limit, "SIGNED", &sd, "i32");
            let floor = self.splat("0xFF7FFFFF", &sd, "f32");
            let p = ty(&sd, "i1");
            score = self.op(&format!(
                "stablehlo.select {keep}, {score}, {floor} : {p}, {ts}"
            ));
        }
        let top = self.reduce(&score, &sd, 2, ReduceOp::Max);
        let top = self.bcast(&top, &[0, 1], &[h, sq], &sd, "f32");
        let shifted = self.op(&format!("stablehlo.subtract {score}, {top} : {ts}"));
        let num = self.op(&format!("stablehlo.exponential {shifted} : {ts}"));
        let den = self.reduce(&num, &sd, 2, ReduceOp::Sum);
        let den = self.bcast(&den, &[0, 1], &[h, sq], &sd, "f32");
        let prob = self.op(&format!("stablehlo.divide {num}, {den} : {ts}"));
        let ctx = self.dot(&prob, &v, true, (2, 1), [&ts, &tk, &to]);
        self.store(out_buf, &ctx, &od)
    }
}

/// Emits a self-contained StableHLO module specialized to `env`.
pub fn emit_hlo(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<String, String> {
    spec.validate()?;
    let mut args: Vec<String> = Vec::new();
    let mut bufarg = Vec::new();
    for b in &spec.bufs {
        if b.access == super::uop::Access::Write {
            bufarg.push(None);
        } else {
            let t = ty(&shape_dims(b.shape, &spec.dims, env)?, b.dtype.hlo());
            bufarg.push(Some(args.len()));
            args.push(t);
        }
    }
    let mut scalarg = Vec::new();
    for p in &spec.scalars {
        scalarg.push(args.len());
        args.push(ty(&[], p.dtype.hlo()));
    }
    let mut em = Emit {
        spec,
        env,
        body: String::new(),
        next: 0,
        bufarg,
        scalarg,
        results: Vec::new(),
        lets: Vec::new(),
        let_used: Vec::new(),
    };
    match &spec.pattern {
        Pattern::Map { rows, cols, stores } => em.map(*rows, *cols, stores)?,
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => {
            em.row_reduce((*rows, *cols), *op, map_in, *out_buf, post)?;
        }
        Pattern::Gemm {
            m,
            n,
            k,
            batch,
            trans_a,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
        } => em.gemm(
            [*m, *n, *k, *batch],
            [*trans_a, *trans_b, *accum],
            [*a_buf, *b_buf, *c_buf],
            *alpha_param,
            epilogue.as_ref(),
        )?,
        Pattern::CsrAccum {
            slots,
            width,
            vocab,
            dst_buf,
            uniq_buf,
            src_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            scale_param,
        } => em.csr(
            [*slots, *width, *vocab],
            [*dst_buf, *uniq_buf, *src_buf, *off_buf, *cnt_buf, *rows_buf],
            *scale_param,
        )?,
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            causal,
            q_buf,
            k_buf,
            v_buf,
            out_buf,
        } => {
            em.flash(
                [*seq_q, *seq_kv, *heads, *head_dim],
                *causal,
                [*q_buf, *k_buf, *v_buf, *out_buf],
            )?;
        }
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            map_in,
            out_bufs,
        } => em.axis_reduce([*outer, *reduce, *inner], ops, map_in, out_bufs)?,
        Pattern::RaggedGemm { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::SmallSpd { .. } => {
            return Err(format!(
                "{}: dynamic ragged/block-sparse pattern targets Metal 4 / CUDA / TileIR directly",
                spec.name
            ));
        }
        Pattern::TopK {
            rows,
            cols,
            k,
            largest,
            in_buf,
            val_buf,
            idx_buf,
        } => em.topk([*rows, *cols, *k], *largest, [*in_buf, *val_buf, *idx_buf])?,
    }
    let sig: Vec<String> = args
        .iter()
        .enumerate()
        .map(|(i, t)| format!("%arg{i}: {t}"))
        .collect();
    let names: Vec<&str> = em.results.iter().map(|r| r.1.as_str()).collect();
    let types: Vec<&str> = em.results.iter().map(|r| r.2.as_str()).collect();
    Ok(format!(
        "module @{} {{\n  func.func @main({}) -> ({}) {{\n{}    return {} : {}\n  }}\n}}\n",
        spec.name,
        sig.join(", "),
        types.join(", "),
        em.body,
        names.join(", "),
        types.join(", "),
    ))
}
