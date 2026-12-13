//! `dQ` backward passes (dense low-prec, dense TF32, and precomputed-LSE
//! sparse).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::DType;
use super::arith::to_mma;
use super::mem::read_i32;
use super::pool::WireType;
use super::pull_ctx::PullCtx;
use super::pull_io::{
    load_kvt, load_lse, make_pvn, mma_n, mma_tile, perm_mma, perm_n, qb_span, read_pvn,
};
use super::pull_mask::{load_raw1d, pull_mask, rect_mask};
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

fn dq_causal(w: &mut BodyWriter<'_>, ctx: &PullCtx, q0: u64) -> u64 {
    if !ctx.mask.masked() {
        return ctx.sk_v;
    }
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let td_m1 = w.const_i32(ctx.td_i - 1);
    let q_top = w.emit_addi(q0, td_m1, &i32_0d);
    let sq_m1 = w.emit_subi(ctx.sq_v, ctx.c1, &i32_0d);
    let q_max = w.emit_mini(q_top, sq_m1, &i32_0d);
    let dk_sq = w.emit_subi(ctx.sk_v, ctx.sq_v, &i32_0d);
    let qp1 = w.emit_addi(q_max, ctx.c1, &i32_0d);
    let lim = w.emit_addi(dk_sq, qp1, &i32_0d);
    let lim_gt0 = w.emit_cmpi(wire::PRED_GT, lim, ctx.c0, &[]);
    let lim_nn = w.emit_select(lim_gt0, lim, ctx.c0, &i32_0d);
    w.emit_mini(ctx.sk_v, lim_nn, &i32_0d)
}

struct DqLow {
    tn_l: i64,
    tn_s: u64,
    q0: u64,
    kvh: u64,
    pv_k: u64,
    pv_v: u64,
    tq_m: u64,
    tdo_m: u64,
    lse_q: u64,
    d_q: u64,
    t_l2: u64,
}

fn dq_lowds(w: &mut BodyWriter<'_>, ctx: &PullCtx, dl: &DqLow, vt_m: u64, p: u64) -> u64 {
    let mn_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, dl.tn_l]);
    let z_dp = w.zero_tile(DType::F32, &[ctx.td_l, dl.tn_l]);
    let dp_ij = w.emit_mmaf(dl.tdo_m, vt_m, z_dp, &mn_ty);
    let d_qk = w.emit_bcast(dl.d_q, &mn_ty);
    let dp_sub = w.emit_binf(Opcode::SubF, dp_ij, d_qk, &mn_ty);
    let ds = w.emit_binf(Opcode::MulF, p, dp_sub, &mn_ty);
    to_mma(w, ds, ctx.qk_tag, &[ctx.td_l, dl.tn_l])
}

fn dq_lowstep(w: &mut BodyWriter<'_>, ctx: &PullCtx, dl: &DqLow, jt: u64, acc: u64) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let mn_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, dl.tn_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let j0 = w.emit_muli(jt, dl.tn_s, &i32_0d);
    let mask = rect_mask(
        w,
        ctx,
        (dl.q0, ctx.sq_v, ctx.td_l),
        (j0, ctx.sk_v, dl.tn_l),
        false,
    );
    let (tk_raw, _) = read_pvn(
        w,
        ctx,
        dl.pv_k,
        ctx.k_dt,
        [dl.kvh, jt, ctx.c0],
        dl.tn_l,
        dl.t_l2,
    );
    let (tv_raw, _) = read_pvn(
        w,
        ctx,
        dl.pv_v,
        ctx.v_dt,
        [dl.kvh, jt, ctx.c0],
        dl.tn_l,
        dl.t_l2,
    );
    let tk_nt_m = mma_n(w, ctx, tk_raw, ctx.k_dt, ctx.qk_tag, dl.tn_l);
    let kt_m = perm_n(w, ctx, tk_raw, ctx.k_dt, ctx.qk_tag, dl.tn_l);
    let vt_m = perm_n(w, ctx, tv_raw, ctx.v_dt, ctx.dov_tag, dl.tn_l);
    let z_qk = w.zero_tile(DType::F32, &[ctx.td_l, dl.tn_l]);
    let qk = w.emit_mmaf(dl.tq_m, kt_m, z_qk, &mn_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, dl.tn_l]);
    let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &mn_ty);
    let lse_qk = w.emit_bcast(dl.lse_q, &mn_ty);
    let s_sub = w.emit_binf(Opcode::SubF, s_ij, lse_qk, &mn_ty);
    let p_raw = w.emit_unaryf(Opcode::Exp2, s_sub, &mn_ty);
    let z_p = w.zero_tile(DType::F32, &[ctx.td_l, dl.tn_l]);
    let p = w.emit_select(mask, p_raw, z_p, &mn_ty);
    let ds_m = dq_lowds(w, ctx, dl, vt_m, p);
    vec![w.emit_mmaf(ds_m, tk_nt_m, acc, &acc_ty)]
}

fn dq_tfds(w: &mut BodyWriter<'_>, ctx: &PullCtx, tdo_m: u64, vt_m: u64, d_q: u64, p: u64) -> u64 {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let z_dp = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let dp_ij = w.emit_mmaf(tdo_m, vt_m, z_dp, &qk_ty);
    let d_qk = w.emit_bcast(d_q, &qk_ty);
    let dp_sub = w.emit_binf(Opcode::SubF, dp_ij, d_qk, &qk_ty);
    let ds = w.emit_binf(Opcode::MulF, p, dp_sub, &qk_ty);
    to_mma(w, ds, ctx.qk_tag, &[ctx.td_l, ctx.td_l])
}

fn dq_p(w: &mut BodyWriter<'_>, ctx: &PullCtx, qk_lse: [u64; 3], mask: u64) -> u64 {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let z_qk = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let qk = w.emit_mmaf(qk_lse[0], qk_lse[1], z_qk, &qk_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, ctx.td_l]);
    let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &qk_ty);
    let lse_qk = w.emit_bcast(qk_lse[2], &qk_ty);
    let s_sub = w.emit_binf(Opcode::SubF, s_ij, lse_qk, &qk_ty);
    let p_raw = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
    let z_p = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    w.emit_select(mask, p_raw, z_p, &qk_ty)
}

struct DqTf {
    q0: u64,
    kvh: u64,
    tq_m: u64,
    tdo_m: u64,
    lse_q: u64,
    d_q: u64,
    pv_k: u64,
    pv_v: u64,
}

fn dq_tfstep(w: &mut BodyWriter<'_>, ctx: &PullCtx, tf: &DqTf, jt: u64, nit: &[u64]) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let (tk_r1, t_k1) = read_pvn(
        w,
        ctx,
        tf.pv_k,
        ctx.k_dt,
        [tf.kvh, jt, ctx.c0],
        ctx.td_l,
        nit[1],
    );
    let kt_m = perm_mma(w, ctx, tk_r1, ctx.k_dt, ctx.qk_tag);
    let z_qk = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let qk = w.emit_mmaf(tf.tq_m, kt_m, z_qk, &qk_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, ctx.td_l]);
    let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &qk_ty);
    let lse_qk = w.emit_bcast(tf.lse_q, &qk_ty);
    let s_sub = w.emit_binf(Opcode::SubF, s_ij, lse_qk, &qk_ty);
    let p_raw = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
    let j0 = w.emit_muli(jt, ctx.td_s, &i32_0d);
    let mask = pull_mask(w, ctx, (tf.q0, ctx.sq_v), (j0, ctx.sk_v), None);
    let z_p = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let p = w.emit_select(mask, p_raw, z_p, &qk_ty);
    let (tv_r, t_v) = read_pvn(
        w,
        ctx,
        tf.pv_v,
        ctx.v_dt,
        [tf.kvh, jt, ctx.c0],
        ctx.td_l,
        t_k1,
    );
    let vt_m = perm_mma(w, ctx, tv_r, ctx.v_dt, ctx.dov_tag);
    let ds_m = dq_tfds(w, ctx, tf.tdo_m, vt_m, tf.d_q, p);
    let (tk_r2, t_k2) = read_pvn(
        w,
        ctx,
        tf.pv_k,
        ctx.k_dt,
        [tf.kvh, jt, ctx.c0],
        ctx.td_l,
        t_v,
    );
    let tk_nt_m = mma_tile(w, ctx, tk_r2, ctx.k_dt, ctx.qk_tag);
    vec![w.emit_mmaf(ds_m, tk_nt_m, nit[0], &acc_ty), t_k2]
}

pub(super) fn dq_dense(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ids: [u64; 4],
    qdo: (u64, u64),
    acc0: u64,
    t_do: u64,
) -> (u64, u64) {
    let [pid_x, pid_y, q0, kvh] = ids;
    let (tq_m, tdo_m) = qdo;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let (lse_q, t_l1) = load_lse(w, ctx, 8, (ctx.h_safe, ctx.sq_v), pid_y, pid_x, t_do);
    let (d_q, t_l2) = load_lse(w, ctx, 9, (ctx.h_safe, ctx.sq_v), pid_y, pid_x, t_l1);
    let j_lim_s = dq_causal(w, ctx, q0);
    if ctx.qk_tag != TypeTag::TF32 && ctx.dov_tag != TypeTag::TF32 {
        let tn = (ctx.td_i as u32).min(32);
        let tn_l = tn as i64;
        let tn_s = w.const_i32(tn as i32);
        let n_kv = w.emit_divi(j_lim_s, tn_s, wire::ROUND_POSINF, &i32_0d);
        let kv_dims = [ctx.kvh_v, ctx.sk_v, ctx.d_v];
        let pv_k = make_pvn(
            w,
            ctx,
            ctx.k_buf,
            ctx.k_dt,
            kv_dims,
            tn_l,
            Some(wire::PAD_ZERO),
        );
        let pv_v = make_pvn(
            w,
            ctx,
            ctx.v_buf,
            ctx.v_dt,
            kv_dims,
            tn_l,
            Some(wire::PAD_ZERO),
        );
        let dl = DqLow {
            tn_l,
            tn_s,
            q0,
            kvh,
            pv_k,
            pv_v,
            tq_m,
            tdo_m,
            lse_q,
            d_q,
            t_l2,
        };
        let res = w.emit_for(ctx.c0, n_kv, ctx.c1, &[(acc0, acc_ty)], |w, jt, nit| {
            dq_lowstep(w, ctx, &dl, jt, nit[0])
        });
        (res[0], t_l2)
    } else {
        let n_kv = w.emit_divi(j_lim_s, ctx.td_s, wire::ROUND_POSINF, &i32_0d);
        let kv_dims = [ctx.kvh_v, ctx.sk_v, ctx.d_v];
        let pad = Some(wire::PAD_ZERO);
        let tf = DqTf {
            q0,
            kvh,
            tq_m,
            tdo_m,
            lse_q,
            d_q,
            pv_k: make_pvn(w, ctx, ctx.k_buf, ctx.k_dt, kv_dims, ctx.td_l, pad),
            pv_v: make_pvn(w, ctx, ctx.v_buf, ctx.v_dt, kv_dims, ctx.td_l, pad),
        };
        let res = w.emit_for(
            ctx.c0,
            n_kv,
            ctx.c1,
            &[(acc0, acc_ty), (t_l2, WireType::Token)],
            |w, jt, nit| dq_tfstep(w, ctx, &tf, jt, nit),
        );
        (res[0], res[1])
    }
}

struct DqLse {
    q0: u64,
    kvh: u64,
    kv_base: u64,
    tq_m: u64,
    tdo_m: u64,
    lse_q: u64,
    d_q: u64,
}

fn dqlse_load(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    dl: &DqLse,
    buf: usize,
    dt: DType,
    pos: [u64; 3],
    tok: u64,
) -> (u64, u64) {
    let [tile_j, j_pos, b_end] = pos;
    if ctx.fast_tma {
        let kv_dims = [ctx.kvh_v, ctx.sk_v, ctx.d_v];
        load_kvt(w, ctx, buf, dt, kv_dims, [dl.kvh, tile_j, ctx.c0], tok)
    } else {
        load_raw1d(w, ctx, buf, dt, (j_pos, b_end, dl.kv_base), tok)
    }
}

fn dqlse_mask(w: &mut BodyWriter<'_>, ctx: &PullCtx, dl: &DqLse, blk: [u64; 4]) -> u64 {
    let mask0 = pull_mask(w, ctx, (dl.q0, ctx.sq_v), (blk[0], blk[2]), Some(blk[1]));
    if !ctx.fast_tma {
        return mask0;
    }
    let i32_1c = WireType::Tile(TypeTag::I32, vec![1, ctx.td_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![ctx.td_l, ctx.td_l]);
    let ic = w.emit_iota(ctx.td_l);
    let n_rel = w.emit_reshape(ic, &i32_1c);
    let j0_1c = w.bcast_scalar(blk[0], TypeTag::I32, &[1, ctx.td_l]);
    let offs_n = w.emit_addi(j0_1c, n_rel, &i32_1c);
    let bs_1c = w.bcast_scalar(blk[3], TypeTag::I32, &[1, ctx.td_l]);
    let ge_1c = w.emit_cmpi(wire::PRED_GE, offs_n, bs_1c, &[1, ctx.td_l]);
    let ge_bs = w.emit_bcast(ge_1c, &i1_qk);
    w.emit_andi(mask0, ge_bs, &i1_qk)
}

fn dqlse_ds(w: &mut BodyWriter<'_>, ctx: &PullCtx, dl: &DqLse, tv_raw: u64, p: u64) -> u64 {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let vt_m = perm_mma(w, ctx, tv_raw, ctx.v_dt, ctx.dov_tag);
    let z_dp = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let dp_ij = w.emit_mmaf(dl.tdo_m, vt_m, z_dp, &qk_ty);
    let d_qk = w.emit_bcast(dl.d_q, &qk_ty);
    let dp_sub = w.emit_binf(Opcode::SubF, dp_ij, d_qk, &qk_ty);
    let ds = w.emit_binf(Opcode::MulF, p, dp_sub, &qk_ty);
    to_mma(w, ds, ctx.qk_tag, &[ctx.td_l, ctx.td_l])
}

fn dqlse_tile(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    dl: &DqLse,
    blk_info: (u64, u64, u64),
    tile_j: u64,
    nit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let jbase = w.emit_muli(tile_j, ctx.td_s, &i32_0d);
    let j_pos = if ctx.fast_tma {
        jbase
    } else {
        w.emit_addi(blk_info.2, jbase, &i32_0d)
    };
    let pos = [tile_j, j_pos, blk_info.1];
    let mask = dqlse_mask(w, ctx, dl, [j_pos, blk_info.0, blk_info.1, blk_info.2]);
    let (tk_raw, t_k) = dqlse_load(w, ctx, dl, ctx.k_buf, ctx.k_dt, pos, nit[1]);
    let kt_m = perm_mma(w, ctx, tk_raw, ctx.k_dt, ctx.qk_tag);
    let p = dq_p(w, ctx, [dl.tq_m, kt_m, dl.lse_q], mask);
    let (tv_raw, t_v) = dqlse_load(w, ctx, dl, ctx.v_buf, ctx.v_dt, pos, t_k);
    let ds_m = dqlse_ds(w, ctx, dl, tv_raw, p);
    let (tk_r2, t_k2) = dqlse_load(w, ctx, dl, ctx.k_buf, ctx.k_dt, pos, t_v);
    let tk_nt_m = mma_tile(w, ctx, tk_r2, ctx.k_dt, ctx.qk_tag);
    vec![w.emit_mmaf(ds_m, tk_nt_m, nit[0], &acc_ty), t_k2]
}

fn dqlse_sel(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    dl: &DqLse,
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
    let (t_lo, t_hi) = if ctx.fast_tma {
        let lo = w.emit_divi(b_start, ctx.td_s, wire::ROUND_ZERO, &i32_0d);
        let hi_raw = w.emit_divi(b_end, ctx.td_s, wire::ROUND_POSINF, &i32_0d);
        let non_empty = w.emit_cmpi(wire::PRED_LT, b_start, b_end, &[]);
        (lo, w.emit_select(non_empty, hi_raw, lo, &i32_0d))
    } else {
        let span = w.emit_subi(b_end, b_start, &i32_0d);
        let pos = w.emit_cmpi(wire::PRED_GT, span, ctx.c0, &[]);
        let nn = w.emit_select(pos, span, ctx.c0, &i32_0d);
        (
            ctx.c0,
            w.emit_divi(nn, ctx.td_s, wire::ROUND_POSINF, &i32_0d),
        )
    };
    w.emit_for(
        t_lo,
        t_hi,
        ctx.c1,
        &[(sit[0], acc_ty), (t_s, WireType::Token)],
        |w, tile_j, nit| dqlse_tile(w, ctx, dl, (qb, b_end, b_start), tile_j, nit),
    )
}

fn dqlse_qb(w: &mut BodyWriter<'_>, ctx: &PullCtx, dl: &DqLse, qb: u64, oit: &[u64]) -> Vec<u64> {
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
        |w, sb, sit| dqlse_sel(w, ctx, dl, (qb, qb_off), sb, sit),
    )
}

pub(super) fn dq_lse(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ids: [u64; 4],
    qdo: (u64, u64),
    acc0: u64,
    t_do: u64,
) -> (u64, u64) {
    let [pid_x, pid_y, q0, kvh] = ids;
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let (lse_q, t_l1) = load_lse(w, ctx, 9, (ctx.h_safe, ctx.sq_v), pid_y, pid_x, t_do);
    let (d_q, t_l2) = load_lse(w, ctx, 10, (ctx.h_safe, ctx.sq_v), pid_y, pid_x, t_l1);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let (qb_lo, qb_hi_p1) = qb_span(w, ctx, q0);
    let dl = DqLse {
        q0,
        kvh,
        kv_base: w.emit_muli(kvh, ctx.sk_v, &i32_0d),
        tq_m: qdo.0,
        tdo_m: qdo.1,
        lse_q,
        d_q,
    };
    let p2 = w.emit_for(
        qb_lo,
        qb_hi_p1,
        ctx.c1,
        &[(acc0, acc_ty), (t_l2, WireType::Token)],
        |w, qb, oit| dqlse_qb(w, ctx, &dl, qb, oit),
    );
    (p2[0], p2[1])
}
