//! Two-pass recompute `dQ` backward pass when LSE is not precomputed.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::DType;
use super::arith::to_mma;
use super::mem::read_i32;
use super::pool::WireType;
use super::pull_ctx::PullCtx;
use super::pull_io::{finish_lse, qb_span, span_sub};
use super::pull_mask::{kqk_1d, pull_mask, pull_smstep, vdp_1d};
use super::wire::{Opcode, TypeTag};
use super::writer::BodyWriter;

struct DqSlow {
    q0: u64,
    kv_base_s: u64,
    tq_m: u64,
    tdo_m: u64,
    neg_inf_m: u64,
    zero_m: u64,
}

fn dqslow_p1sel(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ds: &DqSlow,
    qb_pair: (u64, u64),
    sb: u64,
    sit: &[u64],
) -> Vec<u64> {
    let (qb, qb_off) = qb_pair;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let m_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
    let (blk, t_s) = read_i32(w, ctx.sel_buf as u64, s_pos, sit[3]);
    let b_start = w.emit_muli(blk, ctx.bs_v, &i32_0d);
    let b_end_cand = w.emit_addi(b_start, ctx.bs_v, &i32_0d);
    let b_end = w.emit_mini(b_end_cand, ctx.sk_v, &i32_0d);
    let n_sub = span_sub(w, b_start, b_end, ctx);
    w.emit_for(
        ctx.c0,
        n_sub,
        ctx.c1,
        &[
            (sit[0], m_ty.clone()),
            (sit[1], m_ty.clone()),
            (sit[2], m_ty),
            (t_s, WireType::Token),
        ],
        |w, sub, nit| {
            let sub_off = w.emit_muli(sub, ctx.td_s, &i32_0d);
            let j0 = w.emit_addi(b_start, sub_off, &i32_0d);
            pull_smstep(
                w,
                ctx,
                (ds.q0, ctx.sq_v, ds.tq_m, ds.tdo_m, Some(qb)),
                (j0, b_end, ds.kv_base_s),
                (ds.neg_inf_m, ds.zero_m),
                nit,
            )
        },
    )
}

fn dqslow_p1qb(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ds: &DqSlow,
    qb: u64,
    oit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let m_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    let (cnt_raw, t_c) = read_i32(w, ctx.cnt_buf as u64, qb, oit[3]);
    let cnt_b = w.emit_mini(cnt_raw, ctx.selk_v, &i32_0d);
    let qb_off = w.emit_muli(qb, ctx.selk_v, &i32_0d);
    w.emit_for(
        ctx.c0,
        cnt_b,
        ctx.c1,
        &[
            (oit[0], m_ty.clone()),
            (oit[1], m_ty.clone()),
            (oit[2], m_ty),
            (t_c, WireType::Token),
        ],
        |w, sb, sit| dqslow_p1sel(w, ctx, ds, (qb, qb_off), sb, sit),
    )
}

fn dqslow_ds(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    s_dp: (u64, u64),
    mask: u64,
    lse: [u64; 3],
) -> u64 {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let zero_qk = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let m_qk = w.emit_bcast(lse[0], &qk_ty);
    let inv_l_qk = w.emit_bcast(lse[1], &qk_ty);
    let d_qk = w.emit_bcast(lse[2], &qk_ty);
    let s_sub = w.emit_binf(Opcode::SubF, s_dp.0, m_qk, &qk_ty);
    let exp_s = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
    let p_raw = w.emit_binf(Opcode::MulF, exp_s, inv_l_qk, &qk_ty);
    let p = w.emit_select(mask, p_raw, zero_qk, &qk_ty);
    let dp_sub = w.emit_binf(Opcode::SubF, s_dp.1, d_qk, &qk_ty);
    let ds_tile = w.emit_binf(Opcode::MulF, p, dp_sub, &qk_ty);
    to_mma(w, ds_tile, ctx.qk_tag, &[ctx.td_l, ctx.td_l])
}

fn dqslow_p2sub(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ds: &DqSlow,
    lse: [u64; 3],
    blk_info: (u64, u64, u64),
    sub: u64,
    nit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let sub_off = w.emit_muli(sub, ctx.td_s, &i32_0d);
    let j0 = w.emit_addi(blk_info.1, sub_off, &i32_0d);
    let (dp_ij, t_v) = vdp_1d(w, ctx, (j0, blk_info.2, ds.kv_base_s), ds.tdo_m, nit[1]);
    let (s_ij, tk_nt_opt, t_k) = kqk_1d(w, ctx, (j0, blk_info.2, ds.kv_base_s), ds.tq_m, true, t_v);
    let tk_nt_m = tk_nt_opt.expect("keep_nt");
    let mask = pull_mask(
        w,
        ctx,
        (ds.q0, ctx.sq_v),
        (j0, blk_info.2),
        Some(blk_info.0),
    );
    let ds_m = dqslow_ds(w, ctx, (s_ij, dp_ij), mask, lse);
    vec![w.emit_mmaf(ds_m, tk_nt_m, nit[0], &acc_ty), t_k]
}

fn dqslow_p2sel(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ds: &DqSlow,
    lse: [u64; 3],
    qb_pair: (u64, u64),
    sb: u64,
    sit: &[u64],
) -> Vec<u64> {
    let (qb, qb_off) = qb_pair;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
    let (blk, t_s) = read_i32(w, ctx.sel_buf as u64, s_pos, sit[1]);
    let b_start = w.emit_muli(blk, ctx.bs_v, &i32_0d);
    let b_end_cand = w.emit_addi(b_start, ctx.bs_v, &i32_0d);
    let b_end = w.emit_mini(b_end_cand, ctx.sk_v, &i32_0d);
    let n_sub = span_sub(w, b_start, b_end, ctx);
    w.emit_for(
        ctx.c0,
        n_sub,
        ctx.c1,
        &[(sit[0], acc_ty), (t_s, WireType::Token)],
        |w, sub, nit| dqslow_p2sub(w, ctx, ds, lse, (qb, b_start, b_end), sub, nit),
    )
}

fn dqslow_p2qb(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ds: &DqSlow,
    lse: [u64; 3],
    qb: u64,
    oit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let (cnt_raw, t_c) = read_i32(w, ctx.cnt_buf as u64, qb, oit[1]);
    let cnt_b = w.emit_mini(cnt_raw, ctx.selk_v, &i32_0d);
    let qb_off = w.emit_muli(qb, ctx.selk_v, &i32_0d);
    w.emit_for(
        ctx.c0,
        cnt_b,
        ctx.c1,
        &[(oit[0], acc_ty), (t_c, WireType::Token)],
        |w, sb, sit| dqslow_p2sel(w, ctx, ds, lse, (qb, qb_off), sb, sit),
    )
}

pub(super) fn dq_slow(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    q0: u64,
    kv_base_s: u64,
    qdo: (u64, u64),
    acc0: u64,
    t_do: u64,
) -> (u64, u64) {
    let (qb_lo, qb_hi_p1) = qb_span(w, ctx, q0);
    let m_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let neg_inf_m = w.splat_f32(f32::NEG_INFINITY, &[ctx.td_l, 1]);
    let zero_m = w.splat_f32(0.0, &[ctx.td_l, 1]);
    let ds = DqSlow {
        q0,
        kv_base_s,
        tq_m: qdo.0,
        tdo_m: qdo.1,
        neg_inf_m,
        zero_m,
    };
    let p1 = w.emit_for(
        qb_lo,
        qb_hi_p1,
        ctx.c1,
        &[
            (neg_inf_m, m_ty.clone()),
            (zero_m, m_ty.clone()),
            (zero_m, m_ty),
            (t_do, WireType::Token),
        ],
        |w, qb, oit| dqslow_p1qb(w, ctx, &ds, qb, oit),
    );
    let (m_safe_f, inv_l_m, d_m) = finish_lse(w, p1[0], p1[1], p1[2], ctx.td_l);
    let p2 = w.emit_for(
        qb_lo,
        qb_hi_p1,
        ctx.c1,
        &[(acc0, acc_ty), (p1[3], WireType::Token)],
        |w, qb, oit| dqslow_p2qb(w, ctx, &ds, [m_safe_f, inv_l_m, d_m], qb, oit),
    );
    (p2[0], p2[1])
}
