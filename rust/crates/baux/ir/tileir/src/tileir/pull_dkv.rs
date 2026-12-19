//! Dense `dK`/`dV` backward passes (low-precision rectangular and TF32).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::DType;
use super::arith::to_mma;
use super::pool::WireType;
use super::pull_ctx::{DkvRun, PullCtx};
use super::pull_io::{
    load_kvt, make_pv3, make_pvn, make_pvr, mma_n, mma_tile, perm_mma, perm_n, read_pvn, read_pvr,
};
use super::pull_mask;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct DkvLow {
    tn_l: i64,
    tn_s: u64,
    kv0: u64,
    pv_q: u64,
    pv_do: u64,
    pv_l: u64,
    pv_d: u64,
    k_m: u64,
    v_m: u64,
    t_v: u64,
}

fn dkv_lowpt(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    dl: &DkvLow,
    qt_lse: (u64, u64),
    mask_t: u64,
) -> u64 {
    let mn_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, dl.tn_l]);
    let z_st = w.zero_tile(DType::F32, &[ctx.td_l, dl.tn_l]);
    let st_raw = w.emit_mmaf(dl.k_m, qt_lse.0, z_st, &mn_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, dl.tn_l]);
    let st_ij = w.emit_binf(Opcode::MulF, st_raw, qk_sc, &mn_ty);
    let lse_t = w.emit_bcast(qt_lse.1, &mn_ty);
    let st_sub = w.emit_binf(Opcode::SubF, st_ij, lse_t, &mn_ty);
    let pt_raw = w.emit_unaryf(Opcode::Exp2, st_sub, &mn_ty);
    let z_p = w.zero_tile(DType::F32, &[ctx.td_l, dl.tn_l]);
    w.emit_select(mask_t, pt_raw, z_p, &mn_ty)
}

fn dkv_lowdk(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    dl: &DkvLow,
    vals: [u64; 4],
    dk_prev: u64,
) -> u64 {
    let mn_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, dl.tn_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let z_dp = w.zero_tile(DType::F32, &[ctx.td_l, dl.tn_l]);
    let dpt_ij = w.emit_mmaf(dl.v_m, vals[0], z_dp, &mn_ty);
    let d_t = w.emit_bcast(vals[1], &mn_ty);
    let dpt_sub = w.emit_binf(Opcode::SubF, dpt_ij, d_t, &mn_ty);
    let dst = w.emit_binf(Opcode::MulF, vals[2], dpt_sub, &mn_ty);
    let dst_m = to_mma(w, dst, ctx.qk_tag, &[ctx.td_l, dl.tn_l]);
    w.emit_mmaf(dst_m, vals[3], dk_prev, &acc_ty)
}

fn dkv_lowstep(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    dl: &DkvLow,
    h: u64,
    qt: u64,
    qit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let q0 = w.emit_muli(qt, dl.tn_s, &i32_0d);
    let mask_t = pull_mask::rect_mask(
        w,
        ctx,
        (q0, ctx.sq_v, dl.tn_l),
        (dl.kv0, ctx.sk_v, ctx.td_l),
        true,
    );
    let (tq_raw, _) = read_pvn(w, ctx, dl.pv_q, ctx.q_dt, [h, qt, ctx.c0], dl.tn_l, dl.t_v);
    let (tdo_raw, _) = read_pvn(
        w,
        ctx,
        dl.pv_do,
        ctx.do_dt,
        [h, qt, ctx.c0],
        dl.tn_l,
        dl.t_v,
    );
    let (lse_r, _) = read_pvr(w, ctx, dl.pv_l, h, qt, dl.tn_l, dl.t_v);
    let (d_r, _) = read_pvr(w, ctx, dl.pv_d, h, qt, dl.tn_l, dl.t_v);
    let tq_m = mma_n(w, ctx, tq_raw, ctx.q_dt, ctx.qk_tag, dl.tn_l);
    let tdo_m = mma_n(w, ctx, tdo_raw, ctx.do_dt, ctx.dov_tag, dl.tn_l);
    let qt_m = perm_n(w, ctx, tq_raw, ctx.q_dt, ctx.qk_tag, dl.tn_l);
    let dot_m = perm_n(w, ctx, tdo_raw, ctx.do_dt, ctx.dov_tag, dl.tn_l);
    let pt = dkv_lowpt(w, ctx, dl, (qt_m, lse_r), mask_t);
    let pt_m = to_mma(w, pt, ctx.dov_tag, &[ctx.td_l, dl.tn_l]);
    let dv_next = w.emit_mmaf(pt_m, tdo_m, qit[1], &acc_ty);
    let dk_next = dkv_lowdk(w, ctx, dl, [dot_m, d_r, pt, tq_m], qit[0]);
    vec![dk_next, dv_next]
}

fn dkv_denselow(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    run: &DkvRun,
    acc0: u64,
    t_in: u64,
) -> (u64, u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let tn = run.td.min(32);
    let tn_l = tn as i64;
    let tn_s = w.const_i32(tn as i32);
    let qt_start = w.emit_divi(run.qi_start, tn_s, wire::ROUND_ZERO, &i32_0d);
    let n_qt = w.emit_divi(ctx.sq_v, tn_s, wire::ROUND_POSINF, &i32_0d);
    let kv_dims = [ctx.kvh_v, ctx.sk_v, ctx.d_v];
    let q_dims = [ctx.h_safe, ctx.sq_v, ctx.d_v];
    let pad = Some(wire::PAD_ZERO);
    let pv_k = make_pv3(w, ctx, ctx.k_buf, ctx.k_dt, kv_dims, pad);
    let pv_v = make_pv3(w, ctx, ctx.v_buf, ctx.v_dt, kv_dims, pad);
    let pv_q = make_pvn(w, ctx, ctx.q_buf, ctx.q_dt, q_dims, tn_l, pad);
    let pv_do = make_pvn(w, ctx, ctx.do_buf, ctx.do_dt, q_dims, tn_l, pad);
    let pv_l = make_pvr(w, ctx, 8, ctx.h_safe, ctx.sq_v, tn_l);
    let pv_d = make_pvr(w, ctx, 9, ctx.h_safe, ctx.sq_v, tn_l);
    let (tk_raw, t_k) = read_pvn(
        w,
        ctx,
        pv_k,
        ctx.k_dt,
        [run.kvh, run.pid_x, ctx.c0],
        ctx.td_l,
        t_in,
    );
    let (tv_raw, t_v) = read_pvn(
        w,
        ctx,
        pv_v,
        ctx.v_dt,
        [run.kvh, run.pid_x, ctx.c0],
        ctx.td_l,
        t_k,
    );
    let dl = DkvLow {
        tn_l,
        tn_s,
        kv0: run.kv0,
        pv_q,
        pv_do,
        pv_l,
        pv_d,
        k_m: mma_tile(w, ctx, tk_raw, ctx.k_dt, ctx.qk_tag),
        v_m: mma_tile(w, ctx, tv_raw, ctx.v_dt, ctx.dov_tag),
        t_v,
    };
    let h_loop = w.emit_for(
        run.h_lo,
        run.h_hi,
        ctx.c1,
        &[(acc0, acc_ty.clone()), (acc0, acc_ty.clone())],
        |w, h, hit| {
            w.emit_for(
                qt_start,
                n_qt,
                ctx.c1,
                &[(hit[0], acc_ty.clone()), (hit[1], acc_ty.clone())],
                |w, qt, qit| dkv_lowstep(w, ctx, &dl, h, qt, qit),
            )
        },
    );
    (h_loop[0], h_loop[1], t_v)
}

struct DkvTf {
    kv0: u64,
    k_m: u64,
    v_m: u64,
    pv_q: u64,
    pv_do: u64,
    pv_l: u64,
    pv_d: u64,
}

fn dkv_tfp(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    tf: &DkvTf,
    qt_m: u64,
    hq_tok: (u64, u64, u64),
    q0: u64,
) -> (u64, u64) {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let z_st = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let st = w.emit_mmaf(tf.k_m, qt_m, z_st, &qk_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, ctx.td_l]);
    let s_ij = w.emit_binf(Opcode::MulF, st, qk_sc, &qk_ty);
    let (lse_t, t_l1) = read_pvr(w, ctx, tf.pv_l, hq_tok.0, hq_tok.1, ctx.td_l, hq_tok.2);
    let lse_qk = w.emit_bcast(lse_t, &qk_ty);
    let s_sub = w.emit_binf(Opcode::SubF, s_ij, lse_qk, &qk_ty);
    let p_raw = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
    let mask_t = pull_mask::rect_mask(
        w,
        ctx,
        (q0, ctx.sq_v, ctx.td_l),
        (tf.kv0, ctx.sk_v, ctx.td_l),
        true,
    );
    let z_p = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    (w.emit_select(mask_t, p_raw, z_p, &qk_ty), t_l1)
}

fn dkv_tfdk(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    tf: &DkvTf,
    dot_m: u64,
    hq_tok: (u64, u64, u64),
    pt: u64,
    dk_prev: u64,
) -> (u64, u64) {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let z_dp = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let dpt_ij = w.emit_mmaf(tf.v_m, dot_m, z_dp, &qk_ty);
    let (d_t, t_l2) = read_pvr(w, ctx, tf.pv_d, hq_tok.0, hq_tok.1, ctx.td_l, hq_tok.2);
    let dq_qk = w.emit_bcast(d_t, &qk_ty);
    let dp_sub = w.emit_binf(Opcode::SubF, dpt_ij, dq_qk, &qk_ty);
    let dst = w.emit_binf(Opcode::MulF, pt, dp_sub, &qk_ty);
    let dst_m = to_mma(w, dst, ctx.qk_tag, &[ctx.td_l, ctx.td_l]);
    let (tq_r2, t_q2) = read_pvn(
        w,
        ctx,
        tf.pv_q,
        ctx.q_dt,
        [hq_tok.0, hq_tok.1, ctx.c0],
        ctx.td_l,
        t_l2,
    );
    let tq_m2 = mma_tile(w, ctx, tq_r2, ctx.q_dt, ctx.qk_tag);
    (w.emit_mmaf(dst_m, tq_m2, dk_prev, &acc_ty), t_q2)
}

fn dkv_tfstep(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    tf: &DkvTf,
    hq: (u64, u64),
    qit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let q0 = w.emit_muli(hq.1, ctx.td_s, &i32_0d);
    let (tq_r, t_q) = read_pvn(
        w,
        ctx,
        tf.pv_q,
        ctx.q_dt,
        [hq.0, hq.1, ctx.c0],
        ctx.td_l,
        qit[2],
    );
    let qt_m = perm_mma(w, ctx, tq_r, ctx.q_dt, ctx.qk_tag);
    let (pt, t_l1) = dkv_tfp(w, ctx, tf, qt_m, (hq.0, hq.1, t_q), q0);
    let (tdo_r, t_do) = read_pvn(
        w,
        ctx,
        tf.pv_do,
        ctx.do_dt,
        [hq.0, hq.1, ctx.c0],
        ctx.td_l,
        t_l1,
    );
    let tdo_m = mma_tile(w, ctx, tdo_r, ctx.do_dt, ctx.dov_tag);
    let pt_m = to_mma(w, pt, ctx.dov_tag, &[ctx.td_l, ctx.td_l]);
    let dv_next = w.emit_mmaf(pt_m, tdo_m, qit[1], &acc_ty);
    let dot_m = perm_mma(w, ctx, tdo_r, ctx.do_dt, ctx.dov_tag);
    let (dk_next, t_l2) = dkv_tfdk(w, ctx, tf, dot_m, (hq.0, hq.1, t_do), pt, qit[0]);
    vec![dk_next, dv_next, t_l2]
}

fn dkv_densetf(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    run: &DkvRun,
    acc0: u64,
    t_in: u64,
) -> (u64, u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let qt_start = w.emit_divi(run.qi_start, ctx.td_s, wire::ROUND_ZERO, &i32_0d);
    let n_qt = w.emit_divi(ctx.sq_v, ctx.td_s, wire::ROUND_POSINF, &i32_0d);
    let kv_dims = [ctx.kvh_v, ctx.sk_v, ctx.d_v];
    let q_dims = [ctx.h_safe, ctx.sq_v, ctx.d_v];
    let pad = Some(wire::PAD_ZERO);
    let (tk_r, t_k0) = load_kvt(
        w,
        ctx,
        ctx.k_buf,
        ctx.k_dt,
        kv_dims,
        [run.kvh, run.pid_x, ctx.c0],
        t_in,
    );
    let (tv_r, t_v0) = load_kvt(
        w,
        ctx,
        ctx.v_buf,
        ctx.v_dt,
        kv_dims,
        [run.kvh, run.pid_x, ctx.c0],
        t_k0,
    );
    let tf = DkvTf {
        kv0: run.kv0,
        k_m: mma_tile(w, ctx, tk_r, ctx.k_dt, ctx.qk_tag),
        v_m: mma_tile(w, ctx, tv_r, ctx.v_dt, ctx.dov_tag),
        pv_q: make_pvn(w, ctx, ctx.q_buf, ctx.q_dt, q_dims, ctx.td_l, pad),
        pv_do: make_pvn(w, ctx, ctx.do_buf, ctx.do_dt, q_dims, ctx.td_l, pad),
        pv_l: make_pvr(w, ctx, 8, ctx.h_safe, ctx.sq_v, ctx.td_l),
        pv_d: make_pvr(w, ctx, 9, ctx.h_safe, ctx.sq_v, ctx.td_l),
    };
    let h_loop = w.emit_for(
        run.h_lo,
        run.h_hi,
        ctx.c1,
        &[
            (acc0, acc_ty.clone()),
            (acc0, acc_ty.clone()),
            (t_v0, WireType::Token),
        ],
        |w, h, hit| {
            w.emit_for(
                qt_start,
                n_qt,
                ctx.c1,
                &[
                    (hit[0], acc_ty.clone()),
                    (hit[1], acc_ty.clone()),
                    (hit[2], WireType::Token),
                ],
                |w, qt, qit| dkv_tfstep(w, ctx, &tf, (h, qt), qit),
            )
        },
    );
    (h_loop[0], h_loop[1], h_loop[2])
}

pub(super) fn dkv_dense(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    run: &DkvRun,
    acc0: u64,
    t_in: u64,
) -> (u64, u64, u64) {
    if ctx.qk_tag != TypeTag::TF32 && ctx.dov_tag != TypeTag::TF32 {
        dkv_denselow(w, ctx, run, acc0, t_in)
    } else {
        dkv_densetf(w, ctx, run, acc0, t_in)
    }
}
