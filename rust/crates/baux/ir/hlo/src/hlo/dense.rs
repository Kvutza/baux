//! Dense StableHLO pattern lowerers (`Map`, `RowReduce`, `AxisReduce`, `TopK`,
//! `Gemm`).

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{Dim, Expr, ReduceOp, Shape};
use super::dialect::{Binary, CmpDir, CmpKind, GatherSpec, Unary};
use super::emit::{Cx, Emit, Res, count, ident, ty};
use super::expr::expr;

pub(super) fn map(em: &mut Emit<'_>, rows: Dim, cols: Dim, stores: &[(usize, Expr)]) -> Res<()> {
    let dims = alloc::vec![em.dim(rows)?, em.dim(cols)?];
    let cx = Cx {
        dims: dims.clone(),
        sym_rc: Some((rows, cols)),
        red: None,
        acc: None,
        axis: None,
    };
    let mut vals = Vec::with_capacity(stores.len());
    for (buf, e) in stores {
        vals.push((*buf, expr(em, e, &cx)?));
    }
    for (buf, v) in vals {
        em.store(buf, &v, &dims)?;
    }
    Ok(())
}

fn post_ctx(
    em: &mut Emit<'_>,
    buf: usize,
    rc: (Dim, Dim),
    full: &[u32],
    red: &str,
    wide: &mut Option<String>,
) -> Res<Cx> {
    let (rows, cols) = rc;
    let (r, c) = (full[0], full[1]);
    let is_col = match em.spec.bufs[buf].shape {
        Shape::Mat(..) | Shape::BatchedMat(..) => true,
        Shape::Vec(d) => d.same_in(cols, &em.spec.dims) && !d.same_in(rows, &em.spec.dims),
        Shape::Scalar => false,
    };
    let elems = count(&em.bufdims(buf)?);
    let want_full = u64::from(r) * u64::from(c);
    let use_full = (is_col && elems == want_full)
        || (!(!is_col && elems == u64::from(r)) && elems == want_full);
    if use_full {
        let b = match wide {
            Some(b) => b.clone(),
            None => {
                let b = em.bcast(red, &[0], &[r], full, "f32");
                *wide = Some(b.clone());
                b
            }
        };
        return Ok(Cx {
            dims: full.to_vec(),
            sym_rc: Some((rows, cols)),
            red: Some(b),
            acc: None,
            axis: None,
        });
    }
    if elems == u64::from(r) {
        return Ok(Cx {
            dims: alloc::vec![r],
            sym_rc: None,
            red: Some(String::from(red)),
            acc: None,
            axis: None,
        });
    }
    Err(format!(
        "{}: post store buf {buf} has {elems} elems, need rows*cols or rows",
        em.spec.name
    ))
}

pub(super) fn row_reduce(
    em: &mut Emit<'_>,
    (rows, cols): (Dim, Dim),
    op: ReduceOp,
    map_in: &Expr,
    out_buf: usize,
    post: &[(usize, Expr)],
) -> Res<()> {
    let (r, c) = (em.dim(rows)?, em.dim(cols)?);
    let full = alloc::vec![r, c];
    let cx = Cx {
        dims: full.clone(),
        sym_rc: Some((rows, cols)),
        red: None,
        acc: None,
        axis: None,
    };
    let x = expr(em, map_in, &cx)?;
    let red = em.reduce(&x, &full, 1, op);
    em.store(out_buf, &red, &[r])?;
    let mut wide: Option<String> = None;
    for (buf, e) in post {
        let pcx = post_ctx(em, *buf, (rows, cols), &full, &red, &mut wide)?;
        let v = expr(em, e, &pcx)?;
        em.store(*buf, &v, &pcx.dims)?;
    }
    Ok(())
}

pub(super) fn axis_reduce(
    em: &mut Emit<'_>,
    sizes: [Dim; 3],
    ops: &[ReduceOp],
    map_in: &[Expr],
    out_bufs: &[usize],
) -> Res<()> {
    let [outer, reduce, inner] = sizes;
    let (o, r, j) = (em.dim(outer)?, em.dim(reduce)?, em.dim(inner)?);
    let full = alloc::vec![o, r, j];
    let cx = Cx {
        dims: full.clone(),
        sym_rc: None,
        red: None,
        acc: None,
        axis: Some((o, r, j)),
    };
    for ((op, e), dst) in ops.iter().zip(map_in).zip(out_bufs) {
        let x = expr(em, e, &cx)?;
        let red = em.reduce(&x, &full, 1, *op);
        em.store(*dst, &red, &[o, j])?;
    }
    Ok(())
}

fn flatidx(off_buf: usize) -> Expr {
    Expr::add(Expr::load(off_buf, Expr::Row), Expr::Col)
}

/// Rewrite `Idx`/`BufElem` to flat segment indexing. In segment context
/// both denote the flat element at `off[row] + col` (CPU reference
/// semantics). Gather clamps out-of-range lanes; the caller masks those
/// lanes to the reduce identity, so clamped reads never contribute.
/// Offsets load as f32 through the shared gather path (exact below 2^24).
fn subidx(e: &Expr, off_buf: usize) -> Expr {
    match e {
        Expr::Idx => flatidx(off_buf),
        Expr::BufElem(i) => Expr::load(*i, flatidx(off_buf)),
        Expr::Load(i, idx) => Expr::load(*i, subidx(idx, off_buf)),
        Expr::Un(op, a) => Expr::Un(*op, Box::new(subidx(a, off_buf))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(subidx(a, off_buf)),
            Box::new(subidx(b, off_buf)),
        ),
        Expr::Fma(a, b, c) => Expr::Fma(
            Box::new(subidx(a, off_buf)),
            Box::new(subidx(b, off_buf)),
            Box::new(subidx(c, off_buf)),
        ),
        Expr::Select(a, b, c) => Expr::Select(
            Box::new(subidx(a, off_buf)),
            Box::new(subidx(b, off_buf)),
            Box::new(subidx(c, off_buf)),
        ),
        Expr::Let(id, rhs, body) => Expr::Let(
            *id,
            Box::new(subidx(rhs, off_buf)),
            Box::new(subidx(body, off_buf)),
        ),
        other => other.clone(),
    }
}

pub(super) fn segment_reduce(
    em: &mut Emit<'_>,
    sizes: [Dim; 2],
    op: ReduceOp,
    map_in: &Expr,
    off_buf: usize,
    out_buf: usize,
) -> Res<()> {
    let [segments, lane] = sizes;
    let (s, l) = (em.dim(segments)?, em.dim(lane)?);
    let dims = alloc::vec![s, l];
    let cx = Cx {
        dims: dims.clone(),
        sym_rc: Some((segments, lane)),
        red: None,
        acc: None,
        axis: None,
    };
    let sub = subidx(map_in, off_buf);
    let x = expr(em, &sub, &cx)?;
    let off_s = expr(em, &Expr::load(off_buf, Expr::Row), &cx)?;
    let off_n = expr(
        em,
        &Expr::load(off_buf, Expr::add(Expr::Row, Expr::c(1.0))),
        &cx,
    )?;
    let t = ty(&dims, "f32");
    let len = em.binary(Binary::Subtract, &off_n, &off_s, &t);
    let col = expr(em, &Expr::Col, &cx)?;
    let pred = em.cmp(CmpDir::Lt, &col, &len, CmpKind::Float, &dims, "f32");
    let fill = em.splat(ident(op), &dims, "f32");
    let (p, tt) = (ty(&dims, "i1"), ty(&dims, "f32"));
    let masked = em.select(&pred, &x, &fill, &p, &tt);
    let red = em.reduce(&masked, &dims, 1, op);
    em.store(out_buf, &red, &[s])
}

fn concat1(em: &mut Emit<'_>, parts: &[String], nt: u32, steps: u32) -> String {
    if parts.is_empty() {
        return em.splat("0.0", &[steps, nt, 16], "f32");
    }
    if parts.len() == 1 {
        return parts[0].clone();
    }
    let one = ty(&[1, nt, 16], "f32");
    let all = ty(&[steps, nt, 16], "f32");
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    let tys = alloc::vec![one.as_str(); parts.len()];
    em.concat(&refs, 0, &tys, &all)
}

fn slice0(em: &mut Emit<'_>, table: &str, k: u32, nt: u32, steps: u32) -> String {
    let kk = em.splat(&k.to_string(), &[1, nt, 1], "i32");
    let ii = em.iota(1, &[1, nt, 1]);
    let t1 = format!("tensor<1x{nt}x1xi32>");
    let pair_ty = format!("tensor<1x{nt}x2xi32>");
    let pair = em.concat(&[&kk, &ii], 2, &[&t1, &t1], &pair_ty);
    let (tt, ti, to) = (
        ty(&[steps, nt, 16], "f32"),
        ty(&[1, nt, 2], "i32"),
        ty(&[1, nt, 16], "f32"),
    );
    let g = em.gather(&GatherSpec {
        table,
        picks: &pair,
        offsets: &[2],
        collapsed: &[0, 1],
        starts: &[0, 1],
        vdim: 2,
        slice: &[1, 1, 16],
        table_ty: &tt,
        picks_ty: &ti,
        out_ty: &to,
    });
    em.reshape(&g, &[1, nt, 16], &[nt, 4, 4], "f32")
}

fn sink4b(em: &mut Emit<'_>, tokens: Dim, steps: u32) -> Res<()> {
    if em.spec.bufs.len() != 7 {
        return Err(format!(
            "{}: sink4 bwd expects 7 bufs [dhres m0 ctrl hist_r hist_c draw dlam]",
            em.spec.name
        ));
    }
    let nt = em.dim(tokens)?;
    let m3 = [nt, 4, 4];
    let t3 = ty(&m3, "f32");
    let dh0 = em.load(0, &[nt, 16], "f32")?;
    let dh = em.reshape(&dh0, &[nt, 16], &m3, "f32");
    let m0l = em.load(1, &[nt, 16], "f32")?;
    let m0 = em.reshape(&m0l, &[nt, 16], &m3, "f32");
    let ctrl = em.load(2, &[4], "f32")?;
    let e3 = em.constant("[0.0, 0.0, 0.0, 1.0]", "tensor<4xf32>");
    let raw = em.dot(
        &ctrl,
        &e3,
        false,
        (0, 0),
        ["tensor<4xf32>", "tensor<4xf32>", "tensor<f32>"],
    );
    let (zero_s, one_s) = (em.splat("0.0", &[], "f32"), em.splat("1.0", &[], "f32"));
    let gt = em.cmp(CmpDir::Gt, &raw, &zero_s, CmpKind::Float, &[], "f32");
    let lt = em.cmp(CmpDir::Lt, &raw, &one_s, CmpKind::Float, &[], "f32");
    let inr = em.binary(Binary::And, &gt, &lt, "tensor<i1>");
    let lam = em.clamp(&zero_s, &raw, &one_s, "tensor<f32>");
    let hr = em.load(3, &[steps, nt, 16], "f32")?;
    let hc = em.load(4, &[steps, nt, 16], "f32")?;
    let (ri, ci) = (em.iota(1, &m3), em.iota(2, &m3));
    let pred = em.cmp(CmpDir::Eq, &ri, &ci, CmpKind::Signed, &m3, "i32");
    let (one3, zerom) = (em.splat("1.0", &m3, "f32"), em.splat("0.0", &m3, "f32"));
    let (p, tt) = (ty(&m3, "i1"), ty(&m3, "f32"));
    let eye = em.select(&pred, &one3, &zerom, &p, &tt);
    let hcl = slice0(em, &hc, steps - 1, nt, steps);
    let diff = em.binary(Binary::Subtract, &hcl, &eye, &t3);
    let prod = em.binary(Binary::Multiply, &dh, &diff, &t3);
    let dl1 = em.reduce(&prod, &m3, 2, ReduceOp::Sum);
    let dl = em.reduce(&dl1, &[nt, 4], 1, ReduceOp::Sum);
    let inrb = em.bcast(&inr, &[], &[], &[nt], "i1");
    let zerot = em.splat("0.0", &[nt], "f32");
    let (p1, t1) = (ty(&[nt], "i1"), ty(&[nt], "f32"));
    let dlam = em.select(&inrb, &dl, &zerot, &p1, &t1);
    let lamb = em.bcast(&lam, &[], &[], &m3, "f32");
    let mut dm = em.binary(Binary::Multiply, &lamb, &dh, &t3);
    let eps = em.splat("1.000000e-20", &m3, "f32");
    for k in (0..steps).rev() {
        let yr = slice0(em, &hr, k, nt, steps);
        let yc = slice0(em, &hc, k, nt, steps);
        let xr = if k == 0 {
            m0.clone()
        } else {
            slice0(em, &hc, k - 1, nt, steps)
        };
        let cs = em.reduce(&yr, &m3, 1, ReduceOp::Sum);
        let csb = em.bcast(&cs, &[0, 2], &[nt, 4], &m3, "f32");
        let csm = em.binary(Binary::Maximum, &csb, &eps, &t3);
        let ydm = em.binary(Binary::Multiply, &yc, &dm, &t3);
        let cdot = em.reduce(&ydm, &m3, 1, ReduceOp::Sum);
        let cdotb = em.bcast(&cdot, &[0, 2], &[nt, 4], &m3, "f32");
        let num = em.binary(Binary::Subtract, &dm, &cdotb, &t3);
        let dmr = em.binary(Binary::Divide, &num, &csm, &t3);
        let rs = em.reduce(&xr, &m3, 2, ReduceOp::Sum);
        let rsb = em.bcast(&rs, &[0, 1], &[nt, 4], &m3, "f32");
        let rsm = em.binary(Binary::Maximum, &rsb, &eps, &t3);
        let ydr = em.binary(Binary::Multiply, &yr, &dmr, &t3);
        let rdot = em.reduce(&ydr, &m3, 2, ReduceOp::Sum);
        let rdotb = em.bcast(&rdot, &[0, 1], &[nt, 4], &m3, "f32");
        let num2 = em.binary(Binary::Subtract, &dmr, &rdotb, &t3);
        dm = em.binary(Binary::Divide, &num2, &rsm, &t3);
    }
    let drawm = em.binary(Binary::Multiply, &dm, &m0, &t3);
    let draw = em.reshape(&drawm, &m3, &[nt, 16], "f32");
    em.store(5, &draw, &[nt, 16])?;
    em.store(6, &dlam, &[nt])
}

pub(super) fn sink4(em: &mut Emit<'_>, tokens: Dim, steps: u32, backward: bool) -> Res<()> {
    if steps == 0 {
        return Err(format!("{}: sink4 steps must be >= 1", em.spec.name));
    }
    if backward {
        return sink4b(em, tokens, steps);
    }
    if em.spec.bufs.len() != 5 {
        return Err(format!(
            "{}: sink4 fwd expects 5 bufs [m0 ctrl hres hist_r hist_c]",
            em.spec.name
        ));
    }
    let nt = em.dim(tokens)?;
    let m3 = [nt, 4, 4];
    let t3 = ty(&m3, "f32");
    let m0 = em.load(0, &[nt, 16], "f32")?;
    let mut m = em.reshape(&m0, &[nt, 16], &m3, "f32");
    let ctrl = em.load(1, &[4], "f32")?;
    let e3 = em.constant("[0.0, 0.0, 0.0, 1.0]", "tensor<4xf32>");
    let raw = em.dot(
        &ctrl,
        &e3,
        false,
        (0, 0),
        ["tensor<4xf32>", "tensor<4xf32>", "tensor<f32>"],
    );
    let (lo, hi) = (em.splat("0.0", &[], "f32"), em.splat("1.0", &[], "f32"));
    let lam = em.clamp(&lo, &raw, &hi, "tensor<f32>");
    let eps = em.splat("1.000000e-20", &m3, "f32");
    let mut hr_parts: Vec<String> = Vec::new();
    let mut hc_parts: Vec<String> = Vec::new();
    for _ in 0..steps {
        let rs = em.reduce(&m, &m3, 2, ReduceOp::Sum);
        let rsb = em.bcast(&rs, &[0, 1], &[nt, 4], &m3, "f32");
        let rsm = em.binary(Binary::Maximum, &rsb, &eps, &t3);
        let rmat = em.binary(Binary::Divide, &m, &rsm, &t3);
        hr_parts.push(em.reshape(&rmat, &m3, &[1, nt, 16], "f32"));
        let cs = em.reduce(&rmat, &m3, 1, ReduceOp::Sum);
        let csb = em.bcast(&cs, &[0, 2], &[nt, 4], &m3, "f32");
        let csm = em.binary(Binary::Maximum, &csb, &eps, &t3);
        let mnew = em.binary(Binary::Divide, &rmat, &csm, &t3);
        hc_parts.push(em.reshape(&mnew, &m3, &[1, nt, 16], "f32"));
        m = mnew;
    }
    let (ri, ci) = (em.iota(1, &m3), em.iota(2, &m3));
    let pred = em.cmp(CmpDir::Eq, &ri, &ci, CmpKind::Signed, &m3, "i32");
    let (one3, zero3) = (em.splat("1.0", &m3, "f32"), em.splat("0.0", &m3, "f32"));
    let (p, tt) = (ty(&m3, "i1"), ty(&m3, "f32"));
    let eye = em.select(&pred, &one3, &zero3, &p, &tt);
    let lamb = em.bcast(&lam, &[], &[], &m3, "f32");
    let one = em.splat("1.0", &[], "f32");
    let onem = em.binary(Binary::Subtract, &one, &lam, "tensor<f32>");
    let onemb = em.bcast(&onem, &[], &[], &m3, "f32");
    let a1 = em.binary(Binary::Multiply, &lamb, &m, &t3);
    let a2 = em.binary(Binary::Multiply, &onemb, &eye, &t3);
    let hres = em.binary(Binary::Add, &a1, &a2, &t3);
    let hres2 = em.reshape(&hres, &m3, &[nt, 16], "f32");
    em.store(2, &hres2, &[nt, 16])?;
    let hr = concat1(em, &hr_parts, nt, steps);
    em.store(3, &hr, &[steps, nt, 16])?;
    let hc = concat1(em, &hc_parts, nt, steps);
    em.store(4, &hc, &[steps, nt, 16])
}

pub(super) fn scan(em: &mut Emit<'_>, sizes: [Dim; 3], bufs: [usize; 4]) -> Res<()> {
    let [rows, steps_dim, lane] = sizes;
    let [a_buf, b_buf, h_buf, out_buf] = bufs;
    let (r, s, l) = (em.dim(rows)?, em.dim(steps_dim)?, em.dim(lane)?);
    let a = em.load(a_buf, &[r, s, l], "f32")?;
    let b = em.load(b_buf, &[r, s, l], "f32")?;
    let h0 = em.load(h_buf, &[r, l], "f32")?;
    let i0 = em.splat("0", &[], "i32");
    let lim = em.splat(&s.to_string(), &[], "i32");
    let zout = em.splat("0.0", &[r, s, l], "f32");
    let (ti, th, tout) = (ty(&[], "i32"), ty(&[r, l], "f32"), ty(&[r, s, l], "f32"));
    let t1 = format!("tensor<{r}x{l}x1xi32>");
    let tidx = format!("tensor<{r}x{l}x3xi32>");
    let cond = em.region(&[&ti, &th, &tout], |em, args| {
        let pred = em.cmp(CmpDir::Lt, &args[0], &lim, CmpKind::Signed, &[], "i32");
        Ok((alloc::vec![pred], alloc::vec![String::from("tensor<i1>")]))
    })?;
    let body = em.region(&[&ti, &th, &tout], |em, args| {
        let row_t = em.iota(0, &[r, l, 1]);
        let lane_t = em.iota(1, &[r, l, 1]);
        let step = em.bcast(&args[0], &[], &[], &[r, l, 1], "i32");
        let idx = em.concat(&[&row_t, &step, &lane_t], 2, &[&t1, &t1, &t1], &tidx);
        let ga = em.gather(&GatherSpec {
            table: &a,
            picks: &idx,
            offsets: &[],
            collapsed: &[0, 1, 2],
            starts: &[0, 1, 2],
            vdim: 2,
            slice: &[1, 1, 1],
            table_ty: &tout,
            picks_ty: &tidx,
            out_ty: &th,
        });
        let gb = em.gather(&GatherSpec {
            table: &b,
            picks: &idx,
            offsets: &[],
            collapsed: &[0, 1, 2],
            starts: &[0, 1, 2],
            vdim: 2,
            slice: &[1, 1, 1],
            table_ty: &tout,
            picks_ty: &tidx,
            out_ty: &th,
        });
        let prod = em.binary(Binary::Multiply, &ga, &args[1], &th);
        let next_h = em.binary(Binary::Add, &prod, &gb, &th);
        let upd = em.reshape(&next_h, &[r, l], &[r, 1, l], "f32");
        let zero = em.splat("0", &[], "i32");
        let upd_ty = format!("tensor<{r}x1x{l}xf32>");
        let next_out = em.update_slice(
            &args[2],
            &upd,
            &[&zero, &args[0], &zero],
            &tout,
            &upd_ty,
            &ti,
        );
        let one = em.splat("1", &[], "i32");
        let next_i = em.binary(Binary::Add, &args[0], &one, &ti);
        Ok((
            alloc::vec![next_i, next_h, next_out],
            alloc::vec![ti.clone(), th.clone(), tout.clone()],
        ))
    })?;
    let res = em.while_loop(&[&i0, &h0, &zout], &[&ti, &th, &tout], &cond, &body);
    em.store(out_buf, &res[2], &[r, s, l])
}

pub(super) fn topk(em: &mut Emit<'_>, sizes: [Dim; 3], largest: bool, bufs: [usize; 3]) -> Res<()> {
    let [rows, cols, k_dim] = sizes;
    let [in_buf, val_buf, idx_buf] = bufs;
    let (r, c, kk) = (em.dim(rows)?, em.dim(cols)?, em.dim(k_dim)?);
    if kk > c {
        return Err(format!("{}: topk k ({kk}) > cols ({c})", em.spec.name));
    }
    let x = em.load(in_buf, &[r, c], "f32")?;
    let xt = ty(&[r, c], "f32");
    // StableHLO has no top_k op: negate for smallest-k, sort descending with a
    // stable comparator, then gather the first k columns of values and indices.
    let src = if largest {
        x.clone()
    } else {
        em.unary(Unary::Negate, &x, &xt)
    };
    let icols = em.iota(1, &[r, c]);
    let itable = ty(&[r, c], "i32");
    let sorted = em.sort_desc(&src, &icols, 1, &xt, &itable)?;
    let (sv, si) = (sorted[0].clone(), sorted[1].clone());
    let (t1, tidx) = (
        format!("tensor<{r}x{kk}x1xi32>"),
        format!("tensor<{r}x{kk}x2xi32>"),
    );
    let row = em.iota(0, &[r, kk, 1]);
    let col = em.iota(1, &[r, kk, 1]);
    let picks = em.concat(&[&row, &col], 2, &[&t1, &t1], &tidx);
    let (vt, it) = (ty(&[r, kk], "f32"), ty(&[r, kk], "i32"));
    let vals = em.gather(&GatherSpec {
        table: &sv,
        picks: &picks,
        offsets: &[],
        collapsed: &[0, 1],
        starts: &[0, 1],
        vdim: 2,
        slice: &[1, 1],
        table_ty: &xt,
        picks_ty: &tidx,
        out_ty: &vt,
    });
    let idx_raw = em.gather(&GatherSpec {
        table: &si,
        picks: &picks,
        offsets: &[],
        collapsed: &[0, 1],
        starts: &[0, 1],
        vdim: 2,
        slice: &[1, 1],
        table_ty: &itable,
        picks_ty: &tidx,
        out_ty: &it,
    });
    let vals = if largest {
        vals
    } else {
        em.unary(Unary::Negate, &vals, &vt)
    };
    let idx = em.convert(&idx_raw, &[r, kk], "i32", "f32");
    em.store(val_buf, &vals, &[r, kk])?;
    em.store(idx_buf, &idx, &[r, kk])?;
    Ok(())
}

fn load_mat(em: &mut Emit<'_>, buf: usize, dims: [u32; 3], bt: u32) -> Res<String> {
    if matches!(em.spec.bufs[buf].shape, Shape::BatchedMat(..)) || bt == 1 {
        return em.load(buf, &dims, "f32");
    }
    let m2 = [dims[1], dims[2]];
    let v = em.load(buf, &m2, "f32")?;
    Ok(em.bcast(&v, &[1, 2], &m2, &dims, "f32"))
}

fn gemm_epilogue(
    em: &mut Emit<'_>,
    ep: &Expr,
    acc: String,
    cdims: [u32; 3],
    mn: (Dim, Dim),
) -> Res<String> {
    let [bt, m, n] = cdims;
    if bt == 1 {
        let acc2 = em.reshape(&acc, &cdims, &[m, n], "f32");
        let cx = Cx {
            dims: alloc::vec![m, n],
            sym_rc: Some(mn),
            red: None,
            acc: Some(acc2),
            axis: None,
        };
        let out2 = expr(em, ep, &cx)?;
        return Ok(em.reshape(&out2, &[m, n], &cdims, "f32"));
    }
    let cx = Cx {
        dims: cdims.to_vec(),
        sym_rc: None,
        red: None,
        acc: Some(acc),
        axis: None,
    };
    expr(em, ep, &cx)
}

pub(super) fn gemm(
    em: &mut Emit<'_>,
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
        em.dim(m_dim)?,
        em.dim(n_dim)?,
        em.dim(k_dim)?,
        em.dim(batch)?,
    );
    let adims = if trans_a { [bt, k, m] } else { [bt, m, k] };
    let bdims = if trans_b { [bt, n, k] } else { [bt, k, n] };
    let cdims = [bt, m, n];
    let a = load_mat(em, a_buf, adims, bt)?;
    let b = load_mat(em, b_buf, bdims, bt)?;
    let (lc, rc) = (if trans_a { 1 } else { 2 }, if trans_b { 2 } else { 1 });
    let tys = [ty(&adims, "f32"), ty(&bdims, "f32"), ty(&cdims, "f32")];
    let mut acc = em.dot(&a, &b, true, (lc, rc), [&tys[0], &tys[1], &tys[2]]);
    if let Some(p) = alpha {
        let s = em.scalar(p, &cdims)?;
        acc = em.binary(Binary::Multiply, &acc, &s, &tys[2]);
    }
    if accum {
        let c = em.load(c_buf, &cdims, "f32")?;
        acc = em.binary(Binary::Add, &acc, &c, &tys[2]);
    }
    if let Some(ep) = epilogue {
        acc = gemm_epilogue(em, ep, acc, cdims, (m_dim, n_dim))?;
    }
    em.store(c_buf, &acc, &cdims)
}
