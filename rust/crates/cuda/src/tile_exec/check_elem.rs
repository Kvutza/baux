use ::bo::bo;
use ::ops::ops;
use ::uop::uop::ReduceOp;
use bayesop::lower::opt_ops;

use super::bits::{fill_vec, pos_vals};
use super::parity_ctx::ParityCtx;
use crate::capture::CudaResult;

pub(super) fn check_topk(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (rows, cols, k) = (4u32, 300u32, 5u32);
    let env = [("rows", rows), ("cols", cols), ("k", k)];
    let inp = fill_vec((rows * cols) as usize, 701, 2.0);
    let out_len = (rows * k) as usize;
    for spec in [bo::bo_topk(false), bo::bo_topk(true)] {
        p.check_spec(
            &spec,
            &env,
            &[],
            &[inp.clone(), vec![0.0; out_len], vec![0.0; out_len]],
            1e-4,
        )?;
    }
    Ok(())
}

pub(super) fn check_segment(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (segs, ln, tot) = (4u32, 64u32, 200u32);
    let env = [
        ("segments", segs),
        ("segments_p1", segs + 1),
        ("lane", ln),
        ("total", tot),
    ];
    let off = vec![0u32, 50, 83, 137, 200];
    for spec in [
        ops::segment_reduce(ReduceOp::Sum),
        ops::segment_reduce(ReduceOp::Max),
    ] {
        p.check_u32(
            &spec,
            &env,
            &[],
            &[
                fill_vec(tot as usize, 901, 1.0),
                vec![],
                vec![0.0; segs as usize],
            ],
            &[vec![], off.clone(), vec![]],
            1e-4,
        )?;
    }
    Ok(())
}

pub(super) fn check_scan(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (rows, steps, lane) = (3u32, 40u32, 33u32);
    let env = [("rows", rows), ("steps", steps), ("lane", lane)];
    let n = (rows * steps * lane) as usize;
    p.check_spec(
        &ops::scan_lin(),
        &env,
        &[],
        &[
            fill_vec(n, 1101, 0.45),
            fill_vec(n, 1102, 1.0),
            fill_vec((rows * lane) as usize, 1103, 1.0),
            vec![0.0; n],
        ],
        1e-4,
    )
}

fn diff_blend(p: &mut ParityCtx<'_>, rows: u32, width: u32, vocab: u32) -> CudaResult<()> {
    let envw = [("rows", rows), ("width", width), ("vocab", vocab)];
    let toks = vec![5u32, u32::MAX, 9, 0, 99, 42, u32::MAX, 7];
    let alpha = vec![0.7f32, 0.0, 1.0, 0.25, 0.5, 0.0, 0.0, 0.1];
    let rw = (rows * width) as usize;
    p.check_u32(
        &ops::diff_blend(),
        &envw,
        &[],
        &[
            vec![],
            alpha.clone(),
            fill_vec((vocab * width) as usize, 1201, 1.0),
            fill_vec(width as usize, 1202, 0.5),
            vec![0.0; rw],
        ],
        &[toks, vec![], vec![], vec![], vec![]],
        1e-4,
    )?;
    let env2 = [("rows", rows), ("width", width)];
    p.check_spec(
        &ops::diff_scale(),
        &env2,
        &[],
        &[fill_vec(rw, 1203, 1.0), alpha, vec![0.0; rows as usize]],
        1e-4,
    )?;
    p.check_spec(
        &ops::diff_apply(),
        &env2,
        &[],
        &[
            fill_vec(rw, 1204, 1.0),
            fill_vec(rows as usize, 1205, 1.0),
            vec![0.0; rw],
        ],
        1e-4,
    )
}

fn diff_logits(p: &mut ParityCtx<'_>, rows: u32, vocab: u32) -> CudaResult<()> {
    let rv = (rows * vocab) as usize;
    let envv = [("rows", rows), ("vocab", vocab)];
    let logits = fill_vec(rv, 1206, 2.0);
    let maxb = fill_vec(rows as usize, 1207, 1.0);
    p.check_spec(
        &ops::diff_max(),
        &envv,
        &[],
        &[logits.clone(), vec![0.0; rows as usize]],
        1e-4,
    )?;
    p.check_spec(
        &ops::diff_score(),
        &envv,
        &[0.7],
        &[
            logits.clone(),
            maxb.clone(),
            fill_vec(rv, 1208, 1.0)
                .into_iter()
                .map(|x| x * 0.25 + 0.5)
                .collect(),
            vec![0.0; rv],
        ],
        1e-4,
    )?;
    p.check_spec(
        &ops::diff_sum(),
        &envv,
        &[0.7],
        &[logits.clone(), maxb.clone(), vec![0.0; rows as usize]],
        1e-3,
    )?;
    let envk = [("rows", rows), ("cols", vocab), ("k", 1u32)];
    p.check_spec(
        &bo::bo_topk(true),
        &envk,
        &[],
        &[
            fill_vec(rv, 1209, 2.0),
            vec![0.0; rows as usize],
            vec![0.0; rows as usize],
        ],
        1e-4,
    )?;
    p.check_spec(
        &ops::diff_prob(),
        &envv,
        &[0.7],
        &[
            logits,
            maxb,
            fill_vec(rows as usize, 1210, 4.0),
            (0..rows).map(|r| (r * 7 % vocab) as f32).collect(),
            vec![0.0; rows as usize],
        ],
        1e-3,
    )
}

pub(super) fn check_diff(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (rows, width, vocab) = (8u32, 64u32, 128u32);
    diff_blend(p, rows, width, vocab)?;
    diff_logits(p, rows, vocab)?;
    let rw = (rows * width) as usize;
    let (hd, d) = (128u32, 64u32);
    let envh = [("rows", rows), ("hd", hd), ("d", d)];
    p.check_spec(
        &ops::diff_pool(),
        &envh,
        &[],
        &[
            fill_vec((rows * hd) as usize, 1211, 1.0),
            fill_vec((hd * d) as usize, 1212, 0.2),
            vec![0.0; rw],
        ],
        2e-3,
    )?;
    p.check_spec(
        &ops::diff_proj(),
        &[("rows", rows), ("d", d)],
        &[],
        &[
            fill_vec(rw, 1213, 1.0),
            fill_vec((d * d) as usize, 1214, 0.2),
            vec![0.0; rw],
        ],
        5e-3,
    )?;
    p.check_spec(
        &ops::diff_scatter(),
        &envh,
        &[],
        &[fill_vec(rw, 1215, 1.0), vec![0.0; (rows * hd) as usize]],
        1e-4,
    )
}

pub(super) fn check_knn(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (q, n, d, k) = (4u32, 200u32, 32u32, 8u32);
    let qk = q * n;
    let env = [("qk", qk), ("q", q), ("n", n), ("d", d)];
    let qidx: Vec<u32> = (0..qk).map(|i| i / n).collect();
    p.check_u32(
        &ops::knn_dist(),
        &env,
        &[],
        &[
            fill_vec((qk * d) as usize, 1301, 1.0),
            fill_vec((q * d) as usize, 1302, 1.0),
            vec![],
            vec![0.0; qk as usize],
        ],
        &[vec![], vec![], qidx, vec![]],
        1e-4,
    )?;
    let envk = [("rows", q), ("cols", n), ("k", k)];
    p.check_spec(
        &bo::bo_topk(false),
        &envk,
        &[],
        &[
            fill_vec(qk as usize, 1303, 2.0),
            vec![0.0; (q * k) as usize],
            vec![0.0; (q * k) as usize],
        ],
        1e-4,
    )
}

pub(super) fn check_maps(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (m, n) = (64u32, 96u32);
    let env = [("m", m), ("n", n)];
    let len = (m * n) as usize;
    p.check_spec(
        &ops::axpby(),
        &env,
        &[1.25, -0.75, 0.5],
        &[
            fill_vec(len, 101, 1.0),
            fill_vec(len, 102, 1.0),
            vec![0.0; len],
        ],
        1e-4,
    )?;

    let (pm, pn) = (48u32, 80u32);
    let plen = (pm * pn) as usize;
    p.check_spec(
        &ops::polya_step(),
        &[("m", pm), ("n", pn)],
        &[0.5, 0.9, 0.25, 0.05, 0.01],
        &[
            fill_vec(plen, 201, 1.0),
            fill_vec(plen, 202, 1.0),
            fill_vec(plen, 203, 1.0),
            pos_vals(pn as usize, 204, 0.1, 2.0),
            vec![0.0; plen],
            vec![0.0; plen],
        ],
        1e-4,
    )?;

    p.check_spec(
        &ops::gaussian_nll(),
        &env,
        &[1e-3],
        &[
            fill_vec(len, 301, 0.5),
            fill_vec(len, 302, 1.5),
            fill_vec(len, 303, 0.5),
            vec![0.0; len],
        ],
        1e-4,
    )?;

    p.check_spec(
        &ops::pinball_loss(),
        &env,
        &[],
        &[
            fill_vec(len, 401, 1.0),
            fill_vec(len, 402, 1.0),
            pos_vals(n as usize, 403, 0.05, 0.9),
            vec![0.0; len],
        ],
        1e-4,
    )?;

    p.check_spec(
        &ops::huber_loss(),
        &env,
        &[0.5],
        &[
            fill_vec(len, 501, 1.0),
            fill_vec(len, 502, 1.0),
            vec![0.0; len],
        ],
        1e-4,
    )
}

pub(super) fn check_reduces(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (m, n) = (32u32, 300u32);
    let env = [("m", m), ("n", n)];
    let x = fill_vec((m * n) as usize, 601, 2.0);
    let w = fill_vec(n as usize, 602, 1.0);
    p.check_spec(
        &ops::lse_max(),
        &env,
        &[],
        &[x.clone(), vec![0.0; m as usize]],
        1e-4,
    )?;

    let mut rowmax = Vec::with_capacity(m as usize);
    for r in 0..m as usize {
        let row = &x[r * n as usize..(r + 1) * n as usize];
        rowmax.push(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    }
    p.check_spec(
        &ops::lse_row(),
        &env,
        &[],
        &[
            x.clone(),
            rowmax,
            vec![0.0; m as usize],
            vec![0.0; m as usize],
        ],
        1e-3,
    )?;

    p.check_spec(
        &ops::rms_norm(),
        &env,
        &[1.0 / (n as f32), 1e-5],
        &[x, w, vec![0.0; m as usize], vec![0.0; (m * n) as usize]],
        1e-3,
    )?;

    let (outer, reduce, inner) = (4u32, 16u32, 96u32);
    let out_len = (outer * inner) as usize;
    p.check_spec(
        &ops::axis_stats(),
        &[("outer", outer), ("reduce", reduce), ("inner", inner)],
        &[],
        &[
            fill_vec((outer * reduce * inner) as usize, 701, 1.5),
            vec![0.0; out_len],
            vec![0.0; out_len],
        ],
        1e-3,
    )
}

fn poly_rows(p: &mut ParityCtx<'_>, m: u32, n: u32, batch: u32, bidx: &[u32]) -> CudaResult<()> {
    let mn = (m * n) as usize;
    p.check_u32(
        &opt_ops::poly_gvec(),
        &[("m", m), ("batch", batch)],
        &[0.1],
        &[
            pos_vals(m as usize, 2101, 0.5, 2.0),
            pos_vals(batch as usize, 2102, 0.5, 2.0),
            vec![],
            vec![0.0; m as usize],
        ],
        &[vec![], vec![], bidx.to_vec(), vec![]],
        1e-4,
    )?;
    p.check_spec(
        &opt_ops::poly_grow(),
        &[("m", m), ("n", n)],
        &[],
        &[
            fill_vec(mn, 2103, 1.5),
            pos_vals(m as usize, 2104, 0.5, 2.0),
            vec![0.0; mn],
        ],
        1e-4,
    )?;
    p.check_u32(
        &opt_ops::poly_gcol(),
        &[("m", m), ("n", n), ("batch", batch)],
        &[],
        &[
            fill_vec(mn, 2105, 1.5),
            fill_vec((batch * n) as usize, 2106, 1.5),
            vec![],
            vec![0.0; mn],
        ],
        &[vec![], vec![], bidx.to_vec(), vec![]],
        1e-4,
    )
}

fn poly_pull(p: &mut ParityCtx<'_>, m: u32, n: u32, batch: u32, bidx: &[u32]) -> CudaResult<()> {
    let mn = (m * n) as usize;
    let bn = (batch * n) as usize;
    p.check_u32(
        &opt_ops::poly_gpull(),
        &[("m", m), ("n", n), ("batch", batch)],
        &[],
        &[
            fill_vec(mn, 2201, 1.5),
            pos_vals(m as usize, 2202, 0.5, 2.0),
            fill_vec(bn, 2203, 1.5),
            vec![],
            vec![0.0; mn],
        ],
        &[vec![], vec![], vec![], bidx.to_vec(), vec![]],
        1e-4,
    )?;
    p.check_u32(
        &opt_ops::poly_fmatch(),
        &[("m", m), ("n", n), ("batch", batch)],
        &[],
        &[
            fill_vec(mn, 2204, 1.5),
            pos_vals(batch as usize, 2205, 0.5, 2.0),
            pos_vals(batch as usize, 2206, 0.5, 2.0),
            vec![],
            vec![0.0; mn],
        ],
        &[vec![], vec![], vec![], bidx.to_vec(), vec![]],
        1e-3,
    )
}

fn poly_red(p: &mut ParityCtx<'_>, side: u32, big: u32, batch: u32) -> CudaResult<()> {
    p.check_spec(
        &opt_ops::poly_cssq(),
        &[("batch", batch), ("side", side), ("big", big)],
        &[],
        &[
            fill_vec((batch * side * big) as usize, 2301, 1.5),
            vec![0.0; (batch * big) as usize],
        ],
        1e-4,
    )?;
    let (m, n) = (batch * side, big * 2);
    let mn = (m * n) as usize;
    p.check_spec(
        &opt_ops::poly_rmsq(),
        &[("m", m), ("n", n)],
        &[0.9],
        &[
            fill_vec(mn, 2302, 1.0),
            fill_vec(mn, 2303, 0.5),
            vec![1.0],
            vec![0.0; m as usize],
        ],
        1e-4,
    )?;
    let mut ctrl = vec![0.0f32; ::executor::target::CTRL_LEN];
    ctrl[::executor::target::CTRL_LR] = 0.01;
    p.check_spec(
        &opt_ops::poly_rstep(),
        &[("m", m), ("n", n)],
        &[0.01, 1.0, 1.0 / (m as f32), 0.9],
        &[
            fill_vec(mn, 2304, 1.0),
            fill_vec(mn, 2305, 0.5),
            fill_vec(mn, 2306, 0.5),
            pos_vals(m as usize, 2307, 0.1, 2.0),
            vec![4.0],
            ctrl,
            vec![1.0],
        ],
        1e-4,
    )
}

fn poly_blk(p: &mut ParityCtx<'_>, bp: u32, bb: u32, batch: u32, bmat: &[u32]) -> CudaResult<()> {
    p.check_spec(
        &opt_ops::poly_sblk(),
        &[("batch", batch)],
        &[0.0625, 0.25, 4.0, 0.0625],
        &[
            pos_vals(batch as usize, 2401, 0.05, 0.5),
            pos_vals(batch as usize, 2405, 10.0, 100.0),
            vec![0.0; batch as usize],
        ],
        1e-4,
    )?;
    p.check_u32(
        &opt_ops::poly_bshift(),
        &[("bp", bp), ("bb", bb), ("batch", batch)],
        &[],
        &[
            fill_vec((bp * bb) as usize, 2402, 1.5),
            fill_vec(bb as usize, 2403, 1.0),
            pos_vals(batch as usize, 2404, 0.5, 2.0),
            vec![],
            vec![0.0; (bp * bb) as usize],
        ],
        &[vec![], vec![], vec![], bmat.to_vec(), vec![]],
        1e-4,
    )
}

pub(super) fn check_polygauge(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (m, n, batch) = (6u32, 8u32, 2u32);
    let bidx: Vec<u32> = (0..m).map(|r| r % batch).collect();
    let bmat: Vec<u32> = (0..m).map(|r| r % batch).collect();
    poly_rows(p, m, n, batch, &bidx)?;
    poly_pull(p, m, n, batch, &bidx)?;
    poly_red(p, 3, 4, batch)?;
    poly_blk(p, m, 2, batch, &bmat)
}
