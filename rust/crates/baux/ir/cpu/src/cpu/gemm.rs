//! CPU reference evaluators for GEMM, ragged MoE GEMM, and CSR accumulation.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{Dim, Expr, Shape};
use super::eval::{Cx, Pos, Run, State, dim, eval_expr, u32_at};

fn gemm_splitk(a: &[f32], b: &[f32], out: &mut [f32], dims: [usize; 4]) {
    let [mv, nv, kv, nb] = dims;
    let n_blk = kv.div_ceil(64);
    for bi in 0..nb {
        let k0 = (((bi * n_blk) / nb) << 6).min(kv);
        let k1 = ((((bi + 1) * n_blk) / nb) << 6).min(kv);
        for i in 0..mv {
            for j in 0..nv {
                let mut acc = 0.0f32;
                for l in k0..k1 {
                    acc += a[i * kv + l] * b[j * kv + l];
                }
                out[bi * mv * nv + i * nv + j] = acc;
            }
        }
    }
}

fn gemm_dot(
    a: &[f32],
    b: &[f32],
    dims: [usize; 3],
    rc: [usize; 2],
    ba: [usize; 2],
    trans: [bool; 2],
) -> f32 {
    let [mv, nv, kv] = dims;
    let [i, j] = rc;
    let [abi, bbi] = ba;
    let [trans_a, trans_b] = trans;
    let mut acc = 0.0f32;
    for l in 0..kv {
        let ai = if trans_a {
            abi * kv * mv + l * mv + i
        } else {
            abi * mv * kv + i * kv + l
        };
        let bj = if trans_b {
            bbi * nv * kv + j * kv + l
        } else {
            bbi * kv * nv + l * nv + j
        };
        acc += a[ai] * b[bj];
    }
    acc
}

pub(super) fn eval_gemm(
    run: &mut Run<'_>,
    sizes: [Dim; 4],
    flags: [bool; 3],
    idx: [usize; 3],
    alpha_param: Option<usize>,
    epilogue: Option<&Expr>,
) -> Result<(), String> {
    let [m, n, k, batch] = sizes;
    let [trans_a, trans_b, accum] = flags;
    let [a_buf, b_buf, c_buf] = idx;
    let spec = run.spec;
    let (mv, nv, kv, nb) = (
        dim(m, &spec.dims, run.env)?,
        dim(n, &spec.dims, run.env)?,
        dim(k, &spec.dims, run.env)?,
        dim(batch, &spec.dims, run.env)?,
    );
    let mut out = run.bufs[c_buf].clone();
    let (a, b) = (&run.bufs[a_buf], &run.bufs[b_buf]);
    if spec.schedule.hint == super::super::uop::OpHint::SplitK {
        gemm_splitk(a, b, &mut out, [mv, nv, kv, nb]);
        run.bufs[c_buf] = out;
        return Ok(());
    }
    let alpha = alpha_param.map_or(1.0, |i| run.scalars[i]);
    let cx = Cx {
        env: run.env,
        scalars: run.scalars,
        rows: m,
        cols: n,
        inner: None,
        nc: nv,
    };
    let a_batched = matches!(spec.bufs[a_buf].shape, Shape::BatchedMat(..));
    let b_batched = matches!(spec.bufs[b_buf].shape, Shape::BatchedMat(..));
    for bi in 0..nb {
        let ba = [
            if a_batched { bi } else { 0 },
            if b_batched { bi } else { 0 },
        ];
        for i in 0..mv {
            for j in 0..nv {
                let acc = gemm_dot(a, b, [mv, nv, kv], [i, j], ba, [trans_a, trans_b]);
                let ci = bi * mv * nv + i * nv + j;
                let base = if accum { out[ci] } else { 0.0 };
                let acc_v = base + alpha * acc;
                out[ci] = if let Some(ep) = epilogue {
                    let pos = Pos {
                        idx: ci,
                        b: bi,
                        r: i,
                        c: j,
                        o: i,
                        j,
                    };
                    let st = State {
                        spec,
                        cx: &cx,
                        bufs: run.bufs,
                        u32_bufs: run.u32_bufs,
                        pos,
                        red: 0.0,
                        acc: acc_v,
                    };
                    eval_expr(ep, &st)?
                } else {
                    acc_v
                };
            }
        }
    }
    run.bufs[c_buf] = out;
    Ok(())
}

fn ragged_row(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    pos: [usize; 3],
    nk: [usize; 2],
    flags: [bool; 2],
    alpha: f32,
) {
    let [e, row, p] = pos;
    let [nv, kv] = nk;
    let [trans_b, accum] = flags;
    for j in 0..nv {
        let mut acc = 0.0f32;
        for l in 0..kv {
            let av = a[row * kv + l];
            let bi = if trans_b {
                (e * nv + j) * kv + l
            } else {
                (e * kv + l) * nv + j
            };
            acc += av * b[bi];
        }
        let ci = p * nv + j;
        let base = if accum { out[ci] } else { 0.0 };
        out[ci] = base + alpha * acc;
    }
}

pub(super) fn eval_ragged(
    run: &mut Run<'_>,
    sizes: [Dim; 3],
    flags: [bool; 2],
    idx: [usize; 5],
    alpha_param: Option<usize>,
) -> Result<(), String> {
    let [experts, n, k] = sizes;
    let [a_buf, b_buf, c_buf, off_buf, tok_buf] = idx;
    let (ne, nv, kv) = (
        dim(experts, &run.spec.dims, run.env)?,
        dim(n, &run.spec.dims, run.env)?,
        dim(k, &run.spec.dims, run.env)?,
    );
    let alpha = alpha_param.map_or(1.0, |i| run.scalars[i]);
    let mut out = core::mem::take(&mut run.bufs[c_buf]);
    let (a, b) = (&run.bufs[a_buf], &run.bufs[b_buf]);
    for e in 0..ne {
        let start = u32_at(run.u32_bufs, off_buf, e)?;
        let end = u32_at(run.u32_bufs, off_buf, e + 1)?;
        for p in start..end {
            let row = u32_at(run.u32_bufs, tok_buf, p)?;
            ragged_row(a, b, &mut out, [e, row, p], [nv, kv], flags, alpha);
        }
    }
    run.bufs[c_buf] = out;
    Ok(())
}

fn csr_slot(
    src: &[f32],
    dst: &mut [f32],
    u32_bufs: &[Vec<u32>],
    s: usize,
    wv: (usize, usize, bool),
    idx: [usize; 4],
    scale: f32,
) -> Result<(), String> {
    let (w, v, row_major) = wv;
    let [uniq_buf, off_buf, cnt_buf, rows_buf] = idx;
    let tok = u32_at(u32_bufs, uniq_buf, s)?;
    if tok >= v {
        return Err(format!("token {tok} >= vocab {v}"));
    }
    let off = u32_at(u32_bufs, off_buf, s)?;
    let cnt = u32_at(u32_bufs, cnt_buf, s)?;
    for r in 0..w {
        let mut sum = 0.0f32;
        for q in off..off + cnt {
            let row = u32_at(u32_bufs, rows_buf, q)?;
            sum += src
                .get(row * w + r)
                .copied()
                .ok_or_else(|| format!("src row {row} out of bounds"))?;
        }
        let at = if row_major { tok * w + r } else { r * v + tok };
        let cell = dst
            .get_mut(at)
            .ok_or_else(|| format!("dst index {at} out of bounds"))?;
        *cell += scale * sum;
    }
    Ok(())
}

pub(super) fn eval_csr(
    run: &mut Run<'_>,
    sizes: [Dim; 3],
    idx: [usize; 6],
    scale_param: usize,
) -> Result<(), String> {
    let [slots, width, vocab] = sizes;
    let [dst_buf, uniq_buf, src_buf, off_buf, cnt_buf, rows_buf] = idx;
    let (ns, w, v) = (
        dim(slots, &run.spec.dims, run.env)?,
        dim(width, &run.spec.dims, run.env)?,
        dim(vocab, &run.spec.dims, run.env)?,
    );
    let scale = run.scalars[scale_param];
    let row_major = matches!(run.spec.bufs[dst_buf].shape, Shape::Mat(r0, _) if r0.same_in(vocab, &run.spec.dims));
    let mut dst = core::mem::take(&mut run.bufs[dst_buf]);
    let src = &run.bufs[src_buf];
    let mut res = Ok(());
    for s in 0..ns {
        if let Err(err) = csr_slot(
            src,
            &mut dst,
            run.u32_bufs,
            s,
            (w, v, row_major),
            [uniq_buf, off_buf, cnt_buf, rows_buf],
            scale,
        ) {
            res = Err(err);
            break;
        }
    }
    run.bufs[dst_buf] = dst;
    res
}
