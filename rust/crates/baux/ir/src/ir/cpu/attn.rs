//! CPU reference evaluators for dense FlashAttention and block-sparse GQA
//! attention.

use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::Dim;
use super::eval::{Run, dim, u32_at};
use baux_semantics::real::Real;

fn softmax_step(
    qrow: &[f32],
    krow: &[f32],
    vrow: &[f32],
    scale: f32,
    mx: &mut f32,
    den: &mut f32,
    acc: &mut [f32],
) {
    let mut dot = 0.0f32;
    for dd in 0..qrow.len() {
        dot += qrow[dd] * krow[dd];
    }
    let s = scale * dot;
    let next = Real::max(*mx, s);
    let corr = Real::exp(*mx - next);
    let w = Real::exp(s - next);
    *den = *den * corr + w;
    for dd in 0..acc.len() {
        acc[dd] = acc[dd] * corr + w * vrow[dd];
    }
    *mx = next;
}

fn finish_row(out: &mut [f32], lse: &mut [f32], row_idx: usize, acc: &[f32], mx: f32, den: f32) {
    let d = acc.len();
    let inv = if den > 0.0 { 1.0 / den } else { 0.0 };
    for dd in 0..d {
        out[row_idx * d + dd] = acc[dd] * inv;
    }
    if !lse.is_empty() {
        lse[row_idx] = if den > 0.0 {
            (mx + Real::ln(den)) * core::f32::consts::LOG2_E
        } else {
            1.0e30
        };
    }
}

pub(super) fn mask_vis(
    mask: super::super::uop::AttnMask,
    c0: usize,
    sq: usize,
    sk: usize,
    qi: usize,
    kj: usize,
) -> bool {
    if !mask.masked() {
        return true;
    }
    let qa = qi as isize + sk as isize - sq as isize;
    qa >= 0 && mask.visible(c0 as u32, qa as u32, kj as u32)
}

pub(super) fn eval_flash(
    run: &mut Run<'_>,
    sizes: [Dim; 5],
    mask: super::super::uop::AttnMask,
    idx: [usize; 4],
) -> Result<(), String> {
    let [seq_q, seq_kv, heads, head_dim, canvas0] = sizes;
    let [q_buf, k_buf, v_buf, out_buf] = idx;
    let (sq, sk) = (
        dim(seq_q, &run.spec.dims, run.env)?,
        dim(seq_kv, &run.spec.dims, run.env)?,
    );
    let (nh, d) = (
        dim(heads, &run.spec.dims, run.env)?,
        dim(head_dim, &run.spec.dims, run.env)?,
    );
    let c0 = dim(canvas0, &run.spec.dims, run.env)?;
    let scale = run
        .scalars
        .first()
        .copied()
        .unwrap_or_else(|| 1.0 / <f32 as Real>::sqrt(<f32 as Real>::from_idx(d)));
    let mut out = core::mem::take(&mut run.bufs[out_buf]);
    let mut lse = if run.bufs.len() > 4 {
        core::mem::take(&mut run.bufs[4])
    } else {
        Vec::new()
    };
    let (q, k, v) = (&run.bufs[q_buf], &run.bufs[k_buf], &run.bufs[v_buf]);
    let mut acc = alloc::vec![0.0f32; d];
    for h in 0..nh {
        for qi in 0..sq {
            let qrow = &q[(h * sq + qi) * d..][..d];
            let (mut mx, mut den) = (f32::NEG_INFINITY, 0.0f32);
            acc.iter_mut().for_each(|a| *a = 0.0);
            for kj in 0..sk {
                if !mask_vis(mask, c0, sq, sk, qi, kj) {
                    continue;
                }
                let kv_off = (h * sk + kj) * d;
                softmax_step(
                    qrow,
                    &k[kv_off..][..d],
                    &v[kv_off..][..d],
                    scale,
                    &mut mx,
                    &mut den,
                    &mut acc,
                );
            }
            finish_row(&mut out, &mut lse, h * sq + qi, &acc, mx, den);
        }
    }
    run.bufs[out_buf] = out;
    if !lse.is_empty() {
        run.bufs[4] = lse;
    }
    Ok(())
}

struct SparseCfg {
    sq: usize,
    sk: usize,
    nh: usize,
    nkvh: usize,
    d: usize,
    bs: usize,
    sk_sel: usize,
    mask: super::super::uop::AttnMask,
    c0: usize,
    scale: f32,
}

fn sparse_row(
    cfg: &SparseCfg,
    qkv: [&[f32]; 3],
    u32_bufs: &[Vec<u32>],
    sel_cnt: [usize; 2],
    hk: [usize; 2],
    qi: usize,
    acc: &mut [f32],
) -> Result<(f32, f32), String> {
    let [q, k, v] = qkv;
    let [sel_buf, cnt_buf] = sel_cnt;
    let [h, kvh] = hk;
    let q_blk = qi / cfg.bs;
    let cnt = u32_at(u32_bufs, cnt_buf, q_blk)?.min(cfg.sk_sel);
    let qrow = &q[(h * cfg.sq + qi) * cfg.d..][..cfg.d];
    let (mut mx, mut den) = (f32::NEG_INFINITY, 0.0f32);
    acc.iter_mut().for_each(|a| *a = 0.0);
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
            softmax_step(
                qrow,
                &k[kv_off..][..cfg.d],
                &v[kv_off..][..cfg.d],
                cfg.scale,
                &mut mx,
                &mut den,
                acc,
            );
        }
    }
    Ok((mx, den))
}

pub(super) fn eval_sparse(
    run: &mut Run<'_>,
    sizes: [Dim; 8],
    mask: super::super::uop::AttnMask,
    idx: [usize; 6],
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
    let [q_buf, k_buf, v_buf, sel_buf, cnt_buf, out_buf] = idx;
    let d = dim(head_dim, &run.spec.dims, run.env)?;
    let cfg = SparseCfg {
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
    let mut out = core::mem::take(&mut run.bufs[out_buf]);
    let mut lse = if run.bufs.len() > 6 {
        core::mem::take(&mut run.bufs[6])
    } else {
        Vec::new()
    };
    let qkv = [
        &run.bufs[q_buf][..],
        &run.bufs[k_buf][..],
        &run.bufs[v_buf][..],
    ];
    let mut acc = alloc::vec![0.0f32; cfg.d];
    let mut err: Option<String> = None;
    'outer: for h in 0..cfg.nh {
        let kvh = (h * cfg.nkvh) / cfg.nh.max(1);
        for qi in 0..cfg.sq {
            match sparse_row(
                &cfg,
                qkv,
                run.u32_bufs,
                [sel_buf, cnt_buf],
                [h, kvh],
                qi,
                &mut acc,
            ) {
                Ok((mx, den)) => finish_row(&mut out, &mut lse, h * cfg.sq + qi, &acc, mx, den),
                Err(e) => {
                    err = Some(e);
                    break 'outer;
                }
            }
        }
    }
    run.bufs[out_buf] = out;
    if !lse.is_empty() {
        run.bufs[6] = lse;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
