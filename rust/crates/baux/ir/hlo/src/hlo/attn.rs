//! Sparse scatter (`CsrAccum`) and attention (`FlashAttn`) StableHLO lowerers.

use alloc::format;
use alloc::string::String;

use super::super::uop::{Dim, ReduceOp, Shape};
use super::dialect::{Binary, CmpDir, CmpKind, GatherSpec, ScatterSpec, Unary};
use super::emit::{Emit, Res, count, lit, ty};

fn csr_mask(em: &mut Emit<'_>, s: u32, p: u32, off: usize, cnt: usize) -> Res<String> {
    let first = em.load(off, &[s], "i32")?;
    let count_s = em.load(cnt, &[s], "i32")?;
    let sp = [s, p];
    let last = em.binary(Binary::Add, &first, &count_s, &ty(&[s], "i32"));
    let lo = em.bcast(&first, &[0], &[s], &sp, "i32");
    let hi = em.bcast(&last, &[0], &[s], &sp, "i32");
    let at = em.iota(1, &sp);
    let ge = em.cmp(CmpDir::Ge, &at, &lo, CmpKind::Signed, &sp, "i32");
    let lt = em.cmp(CmpDir::Lt, &at, &hi, CmpKind::Signed, &sp, "i32");
    let inside = em.binary(Binary::And, &ge, &lt, &ty(&sp, "i1"));
    Ok(em.flag(&inside, &sp))
}

fn csr_gather(em: &mut Emit<'_>, table: &str, picks: &str, nr: u32, p: u32, w: u32) -> String {
    let (tt, tp, tg) = (ty(&[nr, w], "f32"), ty(&[p, 1], "i32"), ty(&[p, w], "f32"));
    let slice = [1u64, u64::from(w)];
    em.gather(&GatherSpec {
        table,
        picks,
        offsets: &[1],
        collapsed: &[0],
        starts: &[0],
        vdim: 1,
        slice: &slice,
        table_ty: &tt,
        picks_ty: &tp,
        out_ty: &tg,
    })
}

pub(super) fn csr(em: &mut Emit<'_>, sizes: [Dim; 3], bufs: [usize; 6], scale: usize) -> Res<()> {
    let [slots, width, vocab] = sizes;
    let [dst, uniq, src, off, cnt, rows] = bufs;
    let (s, w, v) = (em.dim(slots)?, em.dim(width)?, em.dim(vocab)?);
    if w == 0 {
        return Err(format!("{}: width must be nonzero", em.spec.name));
    }
    let p = u32::try_from(count(&em.bufdims(rows)?)).map_err(|_| "rows too long")?;
    let have = count(&em.bufdims(src)?);
    if !have.is_multiple_of(u64::from(w)) {
        return Err(format!(
            "{}: src elems {have} not a multiple of width {w}",
            em.spec.name
        ));
    }
    let nr = u32::try_from(have / u64::from(w)).map_err(|_| "src too long")?;
    let table = em.load(src, &[nr, w], "f32")?;
    let picks = em.load(rows, &[p, 1], "i32")?;
    let slot = em.load(uniq, &[s, 1], "i32")?;
    let mask = csr_mask(em, s, p, off, cnt)?;
    let got = csr_gather(em, &table, &picks, nr, p, w);
    let (tm, tg, tw) = (ty(&[s, p], "f32"), ty(&[p, w], "f32"), ty(&[s, w], "f32"));
    let sums = em.dot(&mask, &got, false, (1, 0), [&tm, &tg, &tw]);
    let k = em.scalar(scale, &[s, w])?;
    let upd = em.binary(Binary::Multiply, &sums, &k, &tw);
    let row_major = matches!(
        em.spec.bufs[dst].shape,
        Shape::Mat(r0, _) if r0.same_in(vocab, &em.spec.dims)
    );
    let dst_dims = if row_major { [v, w] } else { [w, v] };
    let (inserted, mapped) = if row_major {
        (0u32, 0u32)
    } else {
        (1u32, 1u32)
    };
    let base = em.loadz(dst, &dst_dims)?;
    let td = ty(&dst_dims, "f32");
    let ts = ty(&[s, 1], "i32");
    let out = em.scatter_add(&ScatterSpec {
        base: &base,
        picks: &slot,
        updates: &upd,
        window: &[1],
        inserted: &[inserted],
        mapped: &[mapped],
        vdim: 1,
        base_ty: &td,
        picks_ty: &ts,
        upd_ty: &tw,
    })?;
    em.store(dst, &out, &dst_dims)
}

fn flash_mask(
    em: &mut Emit<'_>,
    score: &str,
    sd: [u32; 3],
    ts: &str,
    mask: super::super::uop::AttnMask,
    canvas0: Dim,
) -> Res<String> {
    let [_, sq, sk] = sd;
    let row = em.iota(1, &sd);
    let col = em.iota(2, &sd);
    let shift = i64::from(sk) - i64::from(sq);
    let off = em.splat(&format!("{shift}"), &sd, "i32");
    let qa = em.binary(Binary::Add, &row, &off, &ty(&sd, "i32"));
    let keep = em.cmp(CmpDir::Le, &col, &qa, CmpKind::Signed, &sd, "i32");
    let keep = if mask == super::super::uop::AttnMask::Canvas {
        let c0v = em.dim(canvas0)?;
        let c0 = em.splat(&format!("{c0v}"), &sd, "i32");
        let p1 = ty(&sd, "i1");
        let committed = em.cmp(CmpDir::Lt, &qa, &c0, CmpKind::Signed, &sd, "i32");
        let not_committed = em.cmp(CmpDir::Ge, &qa, &c0, CmpKind::Signed, &sd, "i32");
        let prefix = em.cmp(CmpDir::Lt, &col, &c0, CmpKind::Signed, &sd, "i32");
        let diag = em.cmp(CmpDir::Eq, &col, &qa, CmpKind::Signed, &sd, "i32");
        let in_prefix = em.binary(Binary::Or, &prefix, &diag, &p1);
        let canvas_part = em.binary(Binary::And, &not_committed, &in_prefix, &p1);
        let causal_part = em.binary(Binary::And, &committed, &keep, &p1);
        em.binary(Binary::Or, &causal_part, &canvas_part, &p1)
    } else {
        keep
    };
    let floor = em.splat("0xFF7FFFFF", &sd, "f32");
    let p = ty(&sd, "i1");
    Ok(em.select(&keep, score, &floor, &p, ts))
}

fn flash_softmax(em: &mut Emit<'_>, score: &str, sd: [u32; 3], ts: &str) -> Res<(String, String)> {
    let [h, sq, _] = sd;
    let top = em.reduce(score, &sd, 2, ReduceOp::Max);
    let topb = em.bcast(&top, &[0, 1], &[h, sq], &sd, "f32");
    let shifted = em.binary(Binary::Subtract, score, &topb, ts);
    let num = em.unary(Unary::Exponential, &shifted, ts);
    let den = em.reduce(&num, &sd, 2, ReduceOp::Sum);
    let denb = em.bcast(&den, &[0, 1], &[h, sq], &sd, "f32");
    let prob = em.binary(Binary::Divide, &num, &denb, ts);
    let tl = ty(&[h, sq], "f32");
    let ln_den = em.unary(Unary::Log, &den, &tl);
    let sum = em.binary(Binary::Add, &top, &ln_den, &tl);
    let log2e = em.splat("1.44269504", &[h, sq], "f32");
    let lse = em.binary(Binary::Multiply, &sum, &log2e, &tl);
    Ok((prob, lse))
}

pub(super) fn flash(
    em: &mut Emit<'_>,
    sizes: [Dim; 4],
    mask: super::super::uop::AttnMask,
    canvas0: Dim,
    bufs: [usize; 4],
) -> Res<()> {
    let [seq_q, seq_kv, heads, head_dim] = sizes;
    let [q_buf, k_buf, v_buf, out_buf] = bufs;
    let (sq, sk) = (em.dim(seq_q)?, em.dim(seq_kv)?);
    let (h, d) = (em.dim(heads)?, em.dim(head_dim)?);
    let (qd, kd, sd) = ([h, sq, d], [h, sk, d], [h, sq, sk]);
    let q = em.load(q_buf, &qd, "f32")?;
    let k = em.load(k_buf, &kd, "f32")?;
    let v = em.load(v_buf, &kd, "f32")?;
    let (tq, tk, ts) = (ty(&qd, "f32"), ty(&kd, "f32"), ty(&sd, "f32"));
    let raw = em.dot(&q, &k, true, (2, 2), [&tq, &tk, &ts]);
    let inv = if !em.spec.scalars.is_empty() {
        em.scalar(0, &sd)?
    } else {
        let dd = em.splat(&lit(d as f32)?, &[], "f32");
        let r = em.unary(Unary::Rsqrt, &dd, "tensor<f32>");
        em.bcast(&r, &[], &[], &sd, "f32")
    };
    let mut score = em.binary(Binary::Multiply, &raw, &inv, &ts);
    if mask.masked() {
        score = flash_mask(em, &score, sd, &ts, mask, canvas0)?;
    }
    let (prob, lse) = flash_softmax(em, &score, sd, &ts)?;
    let ctx = em.dot(&prob, &v, true, (2, 1), [&ts, &tk, &tq]);
    em.store(out_buf, &ctx, &qd)?;
    if em.spec.bufs.len() > 4 {
        em.store(4, &lse, &[h, sq])?;
    }
    Ok(())
}
