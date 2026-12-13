//! Elementwise `Expr` lowering to StableHLO operations.

use alloc::format;
use alloc::string::String;

use super::super::uop::{BinOp, Expr, Shape, UnOp};
use super::dialect::{Binary, CmpDir, CmpKind, GatherSpec, Unary};
use super::emit::{Cx, Emit, Res, count, lit, ty};

fn vec_rowcol(em: &mut Emit<'_>, i: usize, len: u32, cx: &Cx) -> Res<String> {
    let dims = &cx.dims;
    let by_col = match (em.spec.bufs[i].shape, cx.sym_rc) {
        (Shape::Vec(d), Some((r_sym, c_sym)))
            if d.same_in(r_sym, &em.spec.dims) && !d.same_in(c_sym, &em.spec.dims) =>
        {
            false
        }
        (Shape::Vec(d), Some((_, c_sym))) if d.same_in(c_sym, &em.spec.dims) => true,
        _ => len == dims[1] && len != dims[0],
    };
    if by_col && len == dims[1] {
        let v = em.load(i, &[dims[1]], "f32")?;
        return Ok(em.bcast(&v, &[1], &[dims[1]], dims, "f32"));
    }
    if len == dims[0] {
        let v = em.load(i, &[dims[0]], "f32")?;
        return Ok(em.bcast(&v, &[0], &[dims[0]], dims, "f32"));
    }
    if len == dims[1] {
        let v = em.load(i, &[dims[1]], "f32")?;
        return Ok(em.bcast(&v, &[1], &[dims[1]], dims, "f32"));
    }
    em.load(i, dims, "f32")
}

fn buf_rowcol(em: &mut Emit<'_>, i: usize, cx: &Cx) -> Res<String> {
    let have = em.bufdims(i)?;
    if have.is_empty() {
        let s = em.load(i, &[], "f32")?;
        return Ok(em.bcast(&s, &[], &[], &cx.dims, "f32"));
    }
    if cx.dims.len() != 2 {
        if have.len() == 1 {
            let len = have[0];
            let axis = if *cx.dims.last().unwrap_or(&len) == len {
                cx.dims.len() - 1
            } else if let Some(pos) = cx.dims.iter().position(|&d| d == len) {
                pos
            } else {
                return Err(format!(
                    "{}: BufRowCol vector length {len} matches no output dim",
                    em.spec.name
                ));
            };
            let v = em.load(i, &have, "f32")?;
            let map = [u32::try_from(axis).map_err(|_| String::from("rank overflow"))?];
            return Ok(em.bcast(&v, &map, &have, &cx.dims, "f32"));
        }
        if have.len() == cx.dims.len() {
            return em.load(i, &cx.dims, "f32");
        }
        if have.len() + 1 == cx.dims.len() && cx.dims.ends_with(&have) {
            let v = em.load(i, &have, "f32")?;
            let base = u32::try_from(cx.dims.len() - have.len())
                .map_err(|_| String::from("rank overflow"))?;
            let map: Vec<u32> = (0..have.len())
                .map(
                    |off| Ok(base + u32::try_from(off).map_err(|_| String::from("rank overflow"))?),
                )
                .collect::<Res<Vec<u32>>>()?;
            return Ok(em.bcast(&v, &map, &have, &cx.dims, "f32"));
        }
        return Err(format!(
            "{}: BufRowCol buffer rank {} incompatible with context rank {}",
            em.spec.name,
            have.len(),
            cx.dims.len()
        ));
    }
    if have.len() == 1 {
        return vec_rowcol(em, i, have[0], cx);
    }
    em.load(i, &cx.dims, "f32")
}

fn load_gather(em: &mut Emit<'_>, i: usize, idx: &Expr, cx: &Cx) -> Res<String> {
    let dims = &cx.dims;
    let n = u32::try_from(count(&em.bufdims(i)?))
        .map_err(|_| format!("{}: load buf {i} too large", em.spec.name))?;
    let table = em.load(i, &[n], "f32")?;
    let idx_f = expr(em, idx, cx)?;
    let idx_i = em.convert(&idx_f, dims, "f32", "i32");
    let mut pd = cx.dims.clone();
    pd.push(1);
    let picks = em.reshape(&idx_i, dims, &pd, "i32");
    let (tt, tp, tg) = (ty(&[n], "f32"), ty(&pd, "i32"), ty(dims, "f32"));
    let vdim =
        u32::try_from(dims.len()).map_err(|_| format!("{}: gather rank overflow", em.spec.name))?;
    Ok(em.gather(&GatherSpec {
        table: &table,
        picks: &picks,
        offsets: &[],
        collapsed: &[0],
        starts: &[0],
        vdim,
        slice: &[1],
        table_ty: &tt,
        picks_ty: &tp,
        out_ty: &tg,
    }))
}

fn expr_mem(em: &mut Emit<'_>, e: &Expr, cx: &Cx) -> Option<Res<String>> {
    match e {
        Expr::BufElem(i) => Some(em.load(*i, &cx.dims, "f32")),
        Expr::BufRowCol(i) => Some(buf_rowcol(em, *i, cx)),
        Expr::Load(i, idx) => Some(load_gather(em, *i, idx, cx)),
        _ => None,
    }
}

fn axis_idx(em: &mut Emit<'_>, red_n: u32, inn: u32, dims: &[u32], t: &str) -> Res<String> {
    let (o, r, j) = (em.iota(0, dims), em.iota(1, dims), em.iota(2, dims));
    let (o, r, j) = (
        em.convert(&o, dims, "i32", "f32"),
        em.convert(&r, dims, "i32", "f32"),
        em.convert(&j, dims, "i32", "f32"),
    );
    let rw = em.splat(&lit(red_n as f32)?, dims, "f32");
    let iw = em.splat(&lit(inn as f32)?, dims, "f32");
    let or = em.binary(Binary::Multiply, &o, &rw, t);
    let orr = em.binary(Binary::Add, &or, &r, t);
    let base = em.binary(Binary::Multiply, &orr, &iw, t);
    Ok(em.binary(Binary::Add, &base, &j, t))
}

fn axis_coord(em: &mut Emit<'_>, e: &Expr, ax: (u32, u32, u32), dims: &[u32]) -> Res<String> {
    let (_, red_n, inn) = ax;
    let t = ty(dims, "f32");
    match e {
        Expr::Row => {
            let (o, j) = (em.iota(0, dims), em.iota(2, dims));
            let (o, j) = (
                em.convert(&o, dims, "i32", "f32"),
                em.convert(&j, dims, "i32", "f32"),
            );
            let w = em.splat(&lit(inn as f32)?, dims, "f32");
            let base = em.binary(Binary::Multiply, &o, &w, &t);
            Ok(em.binary(Binary::Add, &base, &j, &t))
        }
        Expr::Col => {
            let i = em.iota(1, dims);
            Ok(em.convert(&i, dims, "i32", "f32"))
        }
        Expr::Idx => axis_idx(em, red_n, inn, dims, &t),
        _ => unreachable!(),
    }
}

fn expr_coord(em: &mut Emit<'_>, e: &Expr, cx: &Cx) -> Res<String> {
    let dims = &cx.dims;
    if let Some(ax) = cx.axis
        && !matches!(e, Expr::IsDiag)
    {
        return axis_coord(em, e, ax, dims);
    }
    let rank = dims.len();
    let t = ty(dims, "f32");
    match e {
        Expr::Row => {
            let axis = rank.saturating_sub(2);
            let i = em.iota(axis, dims);
            Ok(em.convert(&i, dims, "i32", "f32"))
        }
        Expr::Col => {
            if rank < 2 {
                return Err(format!("{}: Col needs a >= 2-D context", em.spec.name));
            }
            let i = em.iota(rank - 1, dims);
            Ok(em.convert(&i, dims, "i32", "f32"))
        }
        Expr::Idx => {
            let first = em.iota(0, dims);
            let mut acc = em.convert(&first, dims, "i32", "f32");
            for (axis, &dim) in dims.iter().enumerate().skip(1) {
                let width = em.splat(&lit(dim as f32)?, dims, "f32");
                let scaled = em.binary(Binary::Multiply, &acc, &width, &t);
                let i = em.iota(axis, dims);
                let f = em.convert(&i, dims, "i32", "f32");
                acc = em.binary(Binary::Add, &scaled, &f, &t);
            }
            Ok(acc)
        }
        Expr::IsDiag => {
            if rank < 2 {
                return Err(format!("{}: IsDiag needs a >= 2-D context", em.spec.name));
            }
            let (r, c) = (em.iota(rank - 2, dims), em.iota(rank - 1, dims));
            let hit = em.cmp(CmpDir::Eq, &r, &c, CmpKind::Signed, dims, "i32");
            Ok(em.flag(&hit, dims))
        }
        _ => unreachable!(),
    }
}

fn expr_atom(em: &mut Emit<'_>, e: &Expr, cx: &Cx) -> Option<Res<String>> {
    let dims = &cx.dims;
    match e {
        Expr::Param(i) => Some(em.scalar(*i, dims)),
        Expr::Dim(d) => Some(
            em.dim(*d)
                .and_then(|v| lit(v as f32))
                .map(|s| em.splat(&s, dims, "f32")),
        ),
        Expr::RedVal => Some(
            cx.red
                .clone()
                .ok_or_else(|| format!("{}: RedVal outside post store", em.spec.name)),
        ),
        Expr::Acc => Some(
            cx.acc
                .clone()
                .ok_or_else(|| format!("{}: Acc outside Gemm epilogue", em.spec.name)),
        ),
        Expr::ConstF32(v) => Some(lit(*v).map(|s| em.splat(&s, dims, "f32"))),
        Expr::ConstU32(v) => Some(lit(*v as f32).map(|s| em.splat(&s, dims, "f32"))),
        Expr::Row | Expr::Col | Expr::Idx | Expr::IsDiag => Some(expr_coord(em, e, cx)),
        _ => None,
    }
}

fn unop(em: &mut Emit<'_>, op: UnOp, x: &Expr, cx: &Cx) -> Res<String> {
    let dims = &cx.dims;
    let t = ty(dims, "f32");
    let x = expr(em, x, cx)?;
    let op = match op {
        UnOp::Neg => Unary::Negate,
        UnOp::Abs => Unary::Abs,
        UnOp::Sqrt => Unary::Sqrt,
        UnOp::Rsqrt => Unary::Rsqrt,
        UnOp::Exp => Unary::Exponential,
        UnOp::Log => Unary::Log,
        UnOp::Tanh => Unary::Tanh,
        UnOp::ToF32 => return Ok(x),
        UnOp::ToF16 => {
            let h = em.convert(&x, dims, "f32", "f16");
            return Ok(em.convert(&h, dims, "f16", "f32"));
        }
    };
    Ok(em.unary(op, &x, &t))
}

fn binop(em: &mut Emit<'_>, op: BinOp, a: &Expr, b: &Expr, cx: &Cx) -> Res<String> {
    let t = ty(&cx.dims, "f32");
    let (a, b) = (expr(em, a, cx)?, expr(em, b, cx)?);
    let op = match op {
        BinOp::Add => Binary::Add,
        BinOp::Sub => Binary::Subtract,
        BinOp::Mul => Binary::Multiply,
        BinOp::Div => Binary::Divide,
        BinOp::Max => Binary::Maximum,
        BinOp::Min => Binary::Minimum,
    };
    Ok(em.binary(op, &a, &b, &t))
}

pub(super) fn expr(em: &mut Emit<'_>, e: &Expr, cx: &Cx) -> Res<String> {
    if let Some(res) = expr_mem(em, e, cx) {
        return res;
    }
    if let Some(res) = expr_atom(em, e, cx) {
        return res;
    }
    let dims = &cx.dims;
    let t = ty(dims, "f32");
    match e {
        Expr::Un(op, x) => unop(em, *op, x, cx),
        Expr::Bin(op, a, b) => binop(em, *op, a, b, cx),
        Expr::Fma(a, b, c) => {
            let (a, b, c) = (expr(em, a, cx)?, expr(em, b, cx)?, expr(em, c, cx)?);
            let prod = em.binary(Binary::Multiply, &a, &b, &t);
            Ok(em.binary(Binary::Add, &prod, &c, &t))
        }
        Expr::Select(c, a, b) => {
            let (c, a, b) = (expr(em, c, cx)?, expr(em, a, cx)?, expr(em, b, cx)?);
            let zero = em.splat("0.0", dims, "f32");
            let hit = em.cmp(CmpDir::Gt, &c, &zero, CmpKind::Float, dims, "f32");
            let p = ty(dims, "i1");
            Ok(em.select(&hit, &a, &b, &p, &t))
        }
        Expr::Let(id, rhs, body) => {
            let raw = expr(em, rhs, cx)?;
            let bound = em.bind_let(*id, raw);
            em.lets.push((*id, bound));
            let out = expr(em, body, cx);
            em.lets.pop();
            out
        }
        Expr::Var(id) => em
            .lets
            .iter()
            .rev()
            .find(|(k, _)| *k == *id)
            .map(|(_, v)| v.clone())
            .ok_or_else(|| format!("{}: unbound Expr::Var({id})", em.spec.name)),
        _ => unreachable!(),
    }
}
