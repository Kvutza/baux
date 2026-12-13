//! CPU reference evaluator for dense and block-sparse attention pullback
//! (`SparseAttnPull`).

use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{AttnMask, Dim};
use super::attn::mask_vis;
use super::eval::{Run, dim, u32_at};
use baux_semantics::real::Real;

struct PullCfg {
    sq: usize,
    sk: usize,
    nh: usize,
    nkvh: usize,
    d: usize,
    bs: usize,
    sk_sel: usize,
    mask: AttnMask,
    c0: usize,
    scale: f32,
}

struct PullIn<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    d_out: &'a [f32],
}

struct PullOut {
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
}

fn out_head(h: usize, nh: usize, nkvh: usize, dk_h: usize) -> usize {
    let kvh = (h * nkvh) / nh.max(1);
    if dk_h >= nh && nh > nkvh {
        let sq_sp = (dk_h / nh.max(1)).max(1);
        let gqa = (nh / nkvh).max(1);
        kvh * (sq_sp * gqa) + (h % gqa)
    } else {
        kvh
    }
}

fn pair_dots(qrow: &[f32], krow: &[f32], dorow: &[f32], vrow: &[f32]) -> (f32, f32) {
    let (mut dot, mut dp) = (0.0f32, 0.0f32);
    for dd in 0..qrow.len() {
        dot += qrow[dd] * krow[dd];
        dp += dorow[dd] * vrow[dd];
    }
    (dot, dp)
}

fn accum_step(out: &mut PullOut, vecs: [&[f32]; 3], offs: [usize; 2], wgts: [f32; 2]) {
    let [qrow, krow, dorow] = vecs;
    let [dq_off, kv_off] = offs;
    let [p, ds] = wgts;
    for dd in 0..qrow.len() {
        out.dq[dq_off + dd] += ds * krow[dd];
        out.dk[kv_off + dd] += ds * qrow[dd];
        out.dv[kv_off + dd] += p * dorow[dd];
    }
}

fn pull_dense(cfg: &PullCfg, inp: &PullIn<'_>, lse: &[f32], d_dot: &[f32], out: &mut PullOut) {
    for h in 0..cfg.nh {
        let kvh = (h * cfg.nkvh) / cfg.nh.max(1);
        for qi in 0..cfg.sq {
            let lse_nat = lse[h * cfg.sq + qi] * core::f32::consts::LN_2;
            let d_i = d_dot[h * cfg.sq + qi];
            let dq_off = (h * cfg.sq + qi) * cfg.d;
            let qrow = &inp.q[dq_off..][..cfg.d];
            let dorow = &inp.d_out[dq_off..][..cfg.d];
            for kj in 0..cfg.sk {
                if !mask_vis(cfg.mask, cfg.c0, cfg.sq, cfg.sk, qi, kj) {
                    continue;
                }
                let kv_off = (kvh * cfg.sk + kj) * cfg.d;
                let (krow, vrow) = (&inp.k[kv_off..][..cfg.d], &inp.v[kv_off..][..cfg.d]);
                let (dot, dp) = pair_dots(qrow, krow, dorow, vrow);
                let p = Real::exp(cfg.scale * dot - lse_nat);
                let ds = cfg.scale * p * (dp - d_i);
                accum_step(out, [qrow, krow, dorow], [dq_off, kv_off], [p, ds]);
            }
        }
    }
}

fn lse_row(
    cfg: &PullCfg,
    inp: &PullIn<'_>,
    u32_bufs: &[Vec<u32>],
    sel_cnt: [usize; 2],
    pos: [usize; 4],
    lse_d: [f32; 2],
    out: &mut PullOut,
) -> Result<(), String> {
    let [sel_buf, cnt_buf] = sel_cnt;
    let [h, kvh, out_h, qi] = pos;
    let [lse_nat, d_i] = lse_d;
    let q_blk = qi / cfg.bs;
    let cnt = u32_at(u32_bufs, cnt_buf, q_blk)?.min(cfg.sk_sel);
    let dq_off = (h * cfg.sq + qi) * cfg.d;
    let qrow = &inp.q[dq_off..][..cfg.d];
    let dorow = &inp.d_out[dq_off..][..cfg.d];
    for s_idx in 0..cnt {
        let blk = u32_at(u32_bufs, sel_buf, q_blk * cfg.sk_sel + s_idx)?;
        let j_start = blk * cfg.bs;
        let j_end = (j_start + cfg.bs).min(cfg.sk);
        if cfg.mask.masked() && j_start + cfg.sq > qi + cfg.sk {
            continue;
        }
        for kj in j_start..j_end {
            if !mask_vis(cfg.mask, cfg.c0, cfg.sq, cfg.sk, qi, kj) {
                continue;
            }
            let kv_off = (kvh * cfg.sk + kj) * cfg.d;
            let dst_off = (out_h * cfg.sk + kj) * cfg.d;
            let (krow, vrow) = (&inp.k[kv_off..][..cfg.d], &inp.v[kv_off..][..cfg.d]);
            let (dot, dp) = pair_dots(qrow, krow, dorow, vrow);
            let p = Real::exp(cfg.scale * dot - lse_nat);
            let ds = cfg.scale * p * (dp - d_i);
            accum_step(out, [qrow, krow, dorow], [dq_off, dst_off], [p, ds]);
        }
    }
    Ok(())
}

fn pull_lse(
    cfg: &PullCfg,
    inp: &PullIn<'_>,
    u32_bufs: &[Vec<u32>],
    sel_cnt: [usize; 2],
    lse: &[f32],
    d_dot: &[f32],
    out: &mut PullOut,
) -> Result<(), String> {
    let dk_h = out.dk.len() / (cfg.sk * cfg.d).max(1);
    for h in 0..cfg.nh {
        let kvh = (h * cfg.nkvh) / cfg.nh.max(1);
        let out_h = out_head(h, cfg.nh, cfg.nkvh, dk_h);
        for qi in 0..cfg.sq {
            let lse_nat = lse[h * cfg.sq + qi] * core::f32::consts::LN_2;
            let d_i = d_dot[h * cfg.sq + qi];
            lse_row(
                cfg,
                inp,
                u32_bufs,
                sel_cnt,
                [h, kvh, out_h, qi],
                [lse_nat, d_i],
                out,
            )?;
        }
    }
    Ok(())
}

fn collect_entries(
    cfg: &PullCfg,
    inp: &PullIn<'_>,
    u32_bufs: &[Vec<u32>],
    sel_cnt: [usize; 2],
    hk: [usize; 2],
    qi: usize,
    entries: &mut Vec<(usize, f32, f32)>,
) -> Result<f32, String> {
    let [sel_buf, cnt_buf] = sel_cnt;
    let [h, kvh] = hk;
    let q_blk = qi / cfg.bs;
    let cnt = u32_at(u32_bufs, cnt_buf, q_blk)?.min(cfg.sk_sel);
    let qrow = &inp.q[(h * cfg.sq + qi) * cfg.d..][..cfg.d];
    let dorow = &inp.d_out[(h * cfg.sq + qi) * cfg.d..][..cfg.d];
    entries.clear();
    let mut mx = f32::NEG_INFINITY;
    for s_idx in 0..cnt {
        let blk = u32_at(u32_bufs, sel_buf, q_blk * cfg.sk_sel + s_idx)?;
        let j_start = blk * cfg.bs;
        let j_end = (j_start + cfg.bs).min(cfg.sk);
        if cfg.mask.masked() && j_start + cfg.sq > qi + cfg.sk {
            continue;
        }
        for kj in j_start..j_end {
            if !mask_vis(cfg.mask, cfg.c0, cfg.sq, cfg.sk, qi, kj) {
                continue;
            }
            let kv_off = (kvh * cfg.sk + kj) * cfg.d;
            let (dot, dp) = pair_dots(
                qrow,
                &inp.k[kv_off..][..cfg.d],
                dorow,
                &inp.v[kv_off..][..cfg.d],
            );
            let score = cfg.scale * dot;
            mx = Real::max(mx, score);
            entries.push((kj, score, dp));
        }
    }
    Ok(mx)
}

fn pull_recomp(
    cfg: &PullCfg,
    inp: &PullIn<'_>,
    u32_bufs: &[Vec<u32>],
    sel_cnt: [usize; 2],
    out: &mut PullOut,
) -> Result<(), String> {
    let dk_h = out.dk.len() / (cfg.sk * cfg.d).max(1);
    let mut entries: Vec<(usize, f32, f32)> = Vec::new();
    for h in 0..cfg.nh {
        let kvh = (h * cfg.nkvh) / cfg.nh.max(1);
        let out_h = out_head(h, cfg.nh, cfg.nkvh, dk_h);
        for qi in 0..cfg.sq {
            let mx = collect_entries(cfg, inp, u32_bufs, sel_cnt, [h, kvh], qi, &mut entries)?;
            let (mut den, mut d_num) = (0.0f32, 0.0f32);
            for &(_, score, dp) in &entries {
                let w = Real::exp(score - mx);
                den += w;
                d_num += w * dp;
            }
            if den <= 0.0 {
                continue;
            }
            let inv = 1.0 / den;
            let d_i = d_num * inv;
            let dq_off = (h * cfg.sq + qi) * cfg.d;
            let qrow = &inp.q[dq_off..][..cfg.d];
            let dorow = &inp.d_out[dq_off..][..cfg.d];
            for &(kj, score, dp) in &entries {
                let p = Real::exp(score - mx) * inv;
                let ds = cfg.scale * p * (dp - d_i);
                let krow = &inp.k[(kvh * cfg.sk + kj) * cfg.d..][..cfg.d];
                let dst_off = (out_h * cfg.sk + kj) * cfg.d;
                accum_step(out, [qrow, krow, dorow], [dq_off, dst_off], [p, ds]);
            }
        }
    }
    Ok(())
}

pub(super) fn eval_pull(
    run: &mut Run<'_>,
    sizes: [Dim; 8],
    mask: AttnMask,
    idx: [usize; 9],
    scale_param: Option<usize>,
) -> Result<(), String> {
    let [
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        canvas0,
    ] = sizes;
    let [
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        dq_buf,
        dk_buf,
        dv_buf,
    ] = idx;
    let d = dim(head_dim, &run.spec.dims, run.env)?;
    let cfg = PullCfg {
        sq: dim(seq_q, &run.spec.dims, run.env)?,
        sk: dim(seq_kv, &run.spec.dims, run.env)?,
        nh: dim(heads, &run.spec.dims, run.env)?,
        nkvh: dim(kv_heads, &run.spec.dims, run.env)?.max(1),
        d,
        bs: dim(block_size, &run.spec.dims, run.env)?.max(1),
        sk_sel: dim(sel_k, &run.spec.dims, run.env)?,
        mask,
        c0: dim(canvas0, &run.spec.dims, run.env)?,
        scale: scale_param.map_or_else(
            || 1.0 / <f32 as Real>::sqrt(<f32 as Real>::from_idx(d)),
            |i| run.scalars[i],
        ),
    };
    let mut out = PullOut {
        dq: alloc::vec![0.0f32; run.bufs[dq_buf].len()],
        dk: alloc::vec![0.0f32; run.bufs[dk_buf].len()],
        dv: alloc::vec![0.0f32; run.bufs[dv_buf].len()],
    };
    let inp = PullIn {
        q: &run.bufs[q_buf],
        k: &run.bufs[k_buf],
        v: &run.bufs[v_buf],
        d_out: &run.bufs[do_buf],
    };
    if sel_buf == cnt_buf && run.bufs.len() >= 10 {
        pull_dense(&cfg, &inp, &run.bufs[8], &run.bufs[9], &mut out);
    } else if sel_buf != cnt_buf && run.bufs.len() >= 11 {
        pull_lse(
            &cfg,
            &inp,
            run.u32_bufs,
            [sel_buf, cnt_buf],
            &run.bufs[9],
            &run.bufs[10],
            &mut out,
        )?;
    } else {
        pull_recomp(&cfg, &inp, run.u32_bufs, [sel_buf, cnt_buf], &mut out)?;
    }
    run.bufs[dq_buf] = out.dq;
    run.bufs[dk_buf] = out.dk;
    run.bufs[dv_buf] = out.dv;
    Ok(())
}
