use super::super::uop::{BinOp, Dim, Expr, KernelSpec, UnOp};
use alloc::string::String;
use alloc::vec::Vec;

/// Signed Q-format hardware parameters shared with `ocaml/hardware/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtlConfig {
    /// Total signed word width in bits.
    pub bits: u32,
    /// Fractional bits (`value = raw / 2^frac_bits`).
    pub frac_bits: u32,
    /// Parallel elements per beat.
    pub lanes: u32,
    /// Register products / lane results before the reduction.
    pub pipeline: bool,
}

pub(crate) fn clog2(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    }
}

pub(crate) fn ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn qconst(v: f64, cfg: RtlConfig) -> Result<i64, String> {
    if !v.is_finite() {
        return Err("hardcaml: non-finite constant".into());
    }
    let x = v * (1u64 << cfg.frac_bits) as f64;
    let lo = -(1i64 << (cfg.bits - 1));
    let hi = (1i64 << (cfg.bits - 1)) - 1;
    let r = (x + if x >= 0.0 { 0.5 } else { -0.5 }) as i64;
    Ok(r.clamp(lo, hi))
}

pub(crate) fn dim(d: Dim, dims: &[&str], env: &[(&str, u32)]) -> Result<u32, String> {
    let n = d.resolve_in(dims, env)?;
    if n == 0 {
        return Err("hardcaml: zero dimension".into());
    }
    Ok(n)
}

pub(crate) fn buf(spec: &KernelSpec, i: usize) -> Result<String, String> {
    spec.bufs
        .get(i)
        .map(|b| ident(b.name))
        .ok_or_else(|| format!("hardcaml: buf {i} out of range"))
}

pub(crate) fn scalar(spec: &KernelSpec, i: usize) -> Result<String, String> {
    spec.scalars
        .get(i)
        .map(|p| ident(p.name))
        .ok_or_else(|| format!("hardcaml: param {i} out of range"))
}

/// Lane-local lowering context for `Expr` (`sfx` is the lane port suffix).
pub(crate) struct Site<'a> {
    pub(crate) spec: &'a KernelSpec,
    pub(crate) cfg: RtlConfig,
    pub(crate) sfx: String,
    pub(crate) red: bool,
    pub(crate) acc: bool,
}

fn leaf(ins: &mut Vec<String>, name: String) -> String {
    if !ins.contains(&name) {
        ins.push(name.clone());
    }
    name
}

fn qsigned(v: f64, cfg: RtlConfig) -> Result<String, String> {
    Ok(format!(
        "(of_signed_int ~width:{} ({}))",
        cfg.bits,
        qconst(v, cfg)?
    ))
}

fn lower_un(op: UnOp, x: &Expr, s: &Site, ins: &mut Vec<String>) -> Result<String, String> {
    let x = lower(x, s, ins)?;
    match op {
        UnOp::Neg => Ok(format!("(negate {x})")),
        UnOp::Abs => Ok(format!("(let v = {x} in mux2 (msb v) (negate v) v)")),
        UnOp::ToF32 | UnOp::ToF16 => Ok(x),
        _ => Err(format!("hardcaml: {op:?} has no fixed-point lowering")),
    }
}

fn lower_bin(
    op: BinOp,
    a: &Expr,
    b: &Expr,
    s: &Site,
    ins: &mut Vec<String>,
) -> Result<String, String> {
    let (a, b) = (lower(a, s, ins)?, lower(b, s, ins)?);
    let (f, hi) = (s.cfg.frac_bits, s.cfg.bits - 1);
    match op {
        BinOp::Add => Ok(format!("({a} +: {b})")),
        BinOp::Sub => Ok(format!("({a} -: {b})")),
        BinOp::Mul => Ok(format!(
            "(select (sra ({a} *+ {b}) ~by:{f}) ~high:{hi} ~low:0)"
        )),
        BinOp::Max => Ok(format!("(let a = {a} and b = {b} in mux2 (a >+ b) a b)")),
        BinOp::Min => Ok(format!("(let a = {a} and b = {b} in mux2 (a <+ b) a b)")),
        BinOp::Div => Err("hardcaml: Div has no fixed-point lowering".into()),
    }
}

fn lower_coord(e: &Expr, s: &Site, ins: &mut Vec<String>) -> Result<String, String> {
    let w = s.cfg.bits;
    match e {
        Expr::Idx => Ok(leaf(ins, format!("idx{}", s.sfx))),
        Expr::Row => Ok(leaf(ins, "row".to_string())),
        Expr::Col => Ok(leaf(ins, "col".to_string())),
        Expr::IsDiag => {
            let (r, c) = (leaf(ins, "row".to_string()), leaf(ins, "col".to_string()));
            let one = qconst(1.0, s.cfg)?;
            Ok(format!(
                "(mux2 ({r} ==: {c}) (of_signed_int ~width:{w} {one}) (zero {w}))"
            ))
        }
        Expr::Var(id) => Ok(format!("v{id}")),
        _ => Err("hardcaml: indexed Load has no static RTL form".into()),
    }
}

fn lower_leaf(e: &Expr, s: &Site, ins: &mut Vec<String>) -> Result<String, String> {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => {
            Ok(leaf(ins, format!("in_{}{}", buf(s.spec, *i)?, s.sfx)))
        }
        Expr::Param(i) => Ok(leaf(ins, format!("p_{}", scalar(s.spec, *i)?))),
        Expr::Dim(Dim::Lit(v)) => qsigned(f64::from(*v), s.cfg),
        Expr::Dim(Dim::Sym(_) | Dim::Var(_)) => {
            Err("hardcaml: symbolic Dim has no static RTL form".into())
        }
        Expr::RedVal if s.red => Ok("red".to_string()),
        Expr::RedVal => Err("hardcaml: RedVal outside a reduction".into()),
        Expr::Acc if s.acc => Ok("scaled".to_string()),
        Expr::Acc => Err("hardcaml: Acc outside a Gemm epilogue".into()),
        Expr::ConstF32(v) => qsigned(f64::from(*v), s.cfg),
        Expr::ConstU32(v) => qsigned(f64::from(*v), s.cfg),
        _ => lower_coord(e, s, ins),
    }
}

/// Lowers `Expr` to an OCaml `Signal.t` expression of width `bits`.
pub(crate) fn lower(e: &Expr, s: &Site, ins: &mut Vec<String>) -> Result<String, String> {
    let (w, f) = (s.cfg.bits, s.cfg.frac_bits);
    let hi = w - 1;
    match e {
        Expr::Un(op, x) => lower_un(*op, x, s, ins),
        Expr::Bin(op, a, b) => lower_bin(*op, a, b, s, ins),
        Expr::Fma(a, b, c) => {
            let (a, b, c) = (lower(a, s, ins)?, lower(b, s, ins)?, lower(c, s, ins)?);
            Ok(format!(
                "((select (sra ({a} *+ {b}) ~by:{f}) ~high:{hi} ~low:0) +: {c})"
            ))
        }
        Expr::Select(c, t, g) => {
            let (c, t, g) = (lower(c, s, ins)?, lower(t, s, ins)?, lower(g, s, ins)?);
            Ok(format!("(mux2 ({c} >+ zero {w}) {t} {g})"))
        }
        Expr::Let(id, rhs, body) => {
            let r = lower(rhs, s, ins)?;
            let b = lower(body, s, ins)?;
            Ok(format!("(let v{id} = {r} in {b})"))
        }
        _ => lower_leaf(e, s, ins),
    }
}

pub(crate) fn lanes(
    spec: &KernelSpec,
    cfg: RtlConfig,
    e: &Expr,
    ins: &mut Vec<String>,
) -> Result<Vec<String>, String> {
    (0..cfg.lanes)
        .map(|l| {
            let s = Site {
                spec,
                cfg,
                sfx: format!("_{l}"),
                red: false,
                acc: false,
            };
            lower(e, &s, ins)
        })
        .collect()
}
