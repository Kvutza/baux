//! Core StableHLO MLIR emitter state and primitive operation builders.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{Dim, KernelSpec, ReduceOp, Shape};

pub(super) type Res<T> = Result<T, String>;

pub(super) fn ty(dims: &[u32], elem: &str) -> String {
    let mut s = String::from("tensor<");
    for d in dims {
        s.push_str(&format!("{d}x"));
    }
    s.push_str(elem);
    s.push('>');
    s
}

/// MLIR float literal (always has a decimal point; rejects NaN/inf).
pub(super) fn lit(v: f32) -> Res<String> {
    if !v.is_finite() {
        return Err(format!("non-finite constant {v}"));
    }
    let s = format!("{v:e}");
    Ok(match s.find('e') {
        Some(at) if !s[..at].contains('.') => format!("{}.0{}", &s[..at], &s[at..]),
        _ => s,
    })
}

pub(super) fn shape_dims(shape: Shape, dims: &[&str], env: &[(&str, u32)]) -> Res<Vec<u32>> {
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

pub(super) fn count(dims: &[u32]) -> u64 {
    dims.iter().map(|&d| u64::from(d)).product()
}

/// Shape and optional reduced / accumulator value for elementwise evaluation.
pub(super) struct Cx {
    pub dims: Vec<u32>,
    pub sym_rc: Option<(Dim, Dim)>,
    pub red: Option<String>,
    pub acc: Option<String>,
    pub axis: Option<(u32, u32, u32)>,
}

/// Identity element literal for `op`, shared by `reduce` seeds and masked
/// selects so the two can never drift apart.
pub(super) fn ident(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum => "0.0",
        ReduceOp::Max => "0xFF800000",
        ReduceOp::Min => "0x7F800000",
    }
}

pub(super) struct Emit<'a> {
    pub spec: &'a KernelSpec,
    pub env: &'a [(&'a str, u32)],
    pub body: String,
    pub next: u32,
    pub bufarg: Vec<Option<usize>>,
    pub scalarg: Vec<usize>,
    pub results: Vec<(usize, String, String)>,
    pub lets: Vec<(u32, String)>,
    pub let_used: Vec<String>,
}

impl<'a> Emit<'a> {
    pub(super) fn fresh(&mut self) -> String {
        let name = format!("%v{}", self.next);
        self.next += 1;
        name
    }

    pub(super) fn op(&mut self, rhs: &str) -> String {
        let name = self.fresh();
        self.body.push_str(&format!("    {name} = {rhs}\n"));
        name
    }

    /// Emits a generic op with `count` results. MLIR binds `%vN:count = rhs`
    /// and references result `i` as `%vN#i`.
    pub(super) fn opn(&mut self, count: usize, rhs: &str) -> Vec<String> {
        let base = self.fresh();
        if count == 1 {
            self.body.push_str(&format!("    {base} = {rhs}\n"));
            return alloc::vec![base];
        }
        self.body.push_str(&format!("    {base}:{count} = {rhs}\n"));
        (0..count).map(|i| format!("{base}#{i}")).collect()
    }

    pub(super) fn bind_let(&mut self, id: u32, val: String) -> String {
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

    pub(super) fn dim(&self, d: Dim) -> Res<u32> {
        d.resolve_in(&self.spec.dims, self.env)
    }

    pub(super) fn bufdims(&self, buf: usize) -> Res<Vec<u32>> {
        shape_dims(self.spec.bufs[buf].shape, &self.spec.dims, self.env)
    }

    pub(super) fn arg(&self, buf: usize) -> Res<usize> {
        self.bufarg[buf].ok_or_else(|| {
            format!(
                "{}: buf {} ('{}') is write-only and cannot be read",
                self.spec.name, buf, self.spec.bufs[buf].name
            )
        })
    }

    /// Reads `buf` as a tensor of `dims` with element type `to`.
    pub(super) fn load(&mut self, buf: usize, dims: &[u32], to: &str) -> Res<String> {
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
        let from = super::hlo_ty(self.spec.bufs[buf].dtype);
        let name = format!("%arg{}", self.arg(buf)?);
        let flat = self.reshape(&name, &have, dims, from);
        Ok(self.convert(&flat, dims, from, to))
    }

    pub(super) fn loadz(&mut self, buf: usize, dims: &[u32]) -> Res<String> {
        if self.bufarg[buf].is_some() {
            self.load(buf, dims, "f32")
        } else {
            Ok(self.splat("0.0", dims, "f32"))
        }
    }

    /// Records an f32 tensor of `dims` as the function result for `buf`.
    pub(super) fn store(&mut self, buf: usize, val: &str, dims: &[u32]) -> Res<()> {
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
        let to = super::hlo_ty(self.spec.bufs[buf].dtype);
        let cast = self.convert(val, dims, "f32", to);
        let out = self.reshape(&cast, dims, &want, to);
        self.results.push((buf, out, ty(&want, to)));
        Ok(())
    }

    pub(super) fn scalar(&mut self, idx: usize, dims: &[u32]) -> Res<String> {
        let (Some(&k), Some(p)) = (self.scalarg.get(idx), self.spec.scalars.get(idx)) else {
            return Err(format!(
                "{}: scalar param {idx} out of range",
                self.spec.name
            ));
        };
        let from = super::hlo_ty(p.dtype);
        let s = self.convert(&format!("%arg{k}"), &[], from, "f32");
        Ok(self.bcast(&s, &[], &[], dims, "f32"))
    }
}
