//! Two-pass recompute `dK`/`dV` backward pass when LSE is not precomputed.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, ReduceOp};
use super::arith::to_mma;
use super::mem::read_i32;
use super::pool::WireType;
use super::pull_ctx::{DkvRun, PullCtx};
use super::pull_io::{finish_lse, load_kvt, perm_mma, span_sub};
use super::pull_mask::{pull_mask, pull_smstep, qdo_1d};
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct SlowState {
    kv0: u64,
    kvh: u64,
    pid_x: u64,
    kvh_sk: u64,
    h_lo: u64,
    h_hi: u64,
    zero_1k: u64,
    neg_inf_m: u64,
    zero_m: u64,
}

fn slow_mult(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ss: &SlowState,
    qb_off: u64,
    sb: u64,
    mit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let row_1k_ty = WireType::Tile(TypeTag::F32, vec![1, ctx.td_l]);
    let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
    let (blk, t_s) = read_i32(w, ctx.sel_buf as u64, s_pos, mit[1]);
    let bs_b = w.emit_muli(blk, ctx.bs_v, &i32_0d);
    let be_cand = w.emit_addi(bs_b, ctx.bs_v, &i32_0d);
    let be_b = w.emit_mini(be_cand, ctx.sk_v, &i32_0d);
    let iota_1d = w.emit_iota(ctx.td_l);
    let iota_k1 = w.emit_reshape(iota_1d, &WireType::Tile(TypeTag::I32, vec![1, ctx.td_l]));
    let kv0_1k = w.bcast_scalar(ss.kv0, TypeTag::I32, &[1, ctx.td_l]);
    let kj_1k = w.emit_addi(
        kv0_1k,
        iota_k1,
        &WireType::Tile(TypeTag::I32, vec![1, ctx.td_l]),
    );
    let bs_1k = w.bcast_scalar(bs_b, TypeTag::I32, &[1, ctx.td_l]);
    let ge_bs = w.emit_cmpi(wire::PRED_GE, kj_1k, bs_1k, &[1, ctx.td_l]);
    let be_1k = w.bcast_scalar(be_b, TypeTag::I32, &[1, ctx.td_l]);
    let lt_be = w.emit_cmpi(wire::PRED_LT, kj_1k, be_1k, &[1, ctx.td_l]);
    let in_b = w.emit_andi(
        ge_bs,
        lt_be,
        &WireType::Tile(TypeTag::I1, vec![1, ctx.td_l]),
    );
    let one_1k = w.splat_f32(1.0, &[1, ctx.td_l]);
    let zero_1k_l = w.zero_tile(DType::F32, &[1, ctx.td_l]);
    let inc = w.emit_select(in_b, one_1k, zero_1k_l, &row_1k_ty);
    vec![w.emit_binf(Opcode::AddF, mit[0], inc, &row_1k_ty), t_s]
}

fn slow_smsel(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ss: &SlowState,
    q_info: [u64; 5],
    sb: u64,
    sit: &[u64],
) -> Vec<u64> {
    let [qb_off, q0, q1_blk, tq_m, tdo_m] = q_info;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let m_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
    let (blk, t_s) = read_i32(w, ctx.sel_buf as u64, s_pos, sit[3]);
    let bs_b = w.emit_muli(blk, ctx.bs_v, &i32_0d);
    let be_cand = w.emit_addi(bs_b, ctx.bs_v, &i32_0d);
    let be_b = w.emit_mini(be_cand, ctx.sk_v, &i32_0d);
    let n_sub = span_sub(w, bs_b, be_b, ctx);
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
            let sub_o = w.emit_muli(sub, ctx.td_s, &i32_0d);
            let j0 = w.emit_addi(bs_b, sub_o, &i32_0d);
            pull_smstep(
                w,
                ctx,
                (q0, q1_blk, tq_m, tdo_m, None),
                (j0, be_b, ss.kvh_sk),
                (ss.neg_inf_m, ss.zero_m),
                nit,
            )
        },
    )
}

fn slow_peff(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ss: &SlowState,
    q_vals: [u64; 4],
    lse: [u64; 2],
    tok: u64,
) -> (u64, u64, u64) {
    let [q0, q1_blk, tq_m, k_mult_1k] = q_vals;
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let kv_dims = [ctx.kvh_v, ctx.sk_v, ctx.d_v];
    let (tk_r, t_k) = load_kvt(
        w,
        ctx,
        ctx.k_buf,
        ctx.k_dt,
        kv_dims,
        [ss.kvh, ss.pid_x, ctx.c0],
        tok,
    );
    let kt_m = perm_mma(w, ctx, tk_r, ctx.k_dt, ctx.qk_tag);
    let zero_qk = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let qk_tgt = w.emit_mmaf(tq_m, kt_m, zero_qk, &qk_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, ctx.td_l]);
    let s_tgt = w.emit_binf(Opcode::MulF, qk_tgt, qk_sc, &qk_ty);
    let mk_tgt = pull_mask(w, ctx, (q0, q1_blk), (ss.kv0, ctx.sk_v), None);
    let ms_qk = w.emit_bcast(lse[0], &qk_ty);
    let s_sub = w.emit_binf(Opcode::SubF, s_tgt, ms_qk, &qk_ty);
    let exp_tgt = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
    let invl_qk = w.emit_bcast(lse[1], &qk_ty);
    let p_unw = w.emit_binf(Opcode::MulF, exp_tgt, invl_qk, &qk_ty);
    let k_mult_qk = w.emit_bcast(k_mult_1k, &qk_ty);
    let p_tgt = w.emit_binf(Opcode::MulF, p_unw, k_mult_qk, &qk_ty);
    let p_eff = w.emit_select(mk_tgt, p_tgt, zero_qk, &qk_ty);
    (p_eff, zero_qk, t_k)
}

fn slow_tgt(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ss: &SlowState,
    q_vals: [u64; 5],
    lse: [u64; 3],
    accs: [u64; 3],
) -> Vec<u64> {
    let [q0, q1_blk, tq_m, tdo_m, k_mult_1k] = q_vals;
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let kv_dims = [ctx.kvh_v, ctx.sk_v, ctx.d_v];
    let (p_eff, zero_qk, t_k) = slow_peff(
        w,
        ctx,
        ss,
        [q0, q1_blk, tq_m, k_mult_1k],
        [lse[0], lse[1]],
        accs[2],
    );
    let pt = w.emit_permute(p_eff, &[1, 0], &qk_ty);
    let pt_m = to_mma(w, pt, ctx.dov_tag, &[ctx.td_l, ctx.td_l]);
    let dv_next = w.emit_mmaf(pt_m, tdo_m, accs[1], &acc_ty);
    let (tv_r, t_v) = load_kvt(
        w,
        ctx,
        ctx.v_buf,
        ctx.v_dt,
        kv_dims,
        [ss.kvh, ss.pid_x, ctx.c0],
        t_k,
    );
    let vt_m = perm_mma(w, ctx, tv_r, ctx.v_dt, ctx.dov_tag);
    let dp_tgt = w.emit_mmaf(tdo_m, vt_m, zero_qk, &qk_ty);
    let d_qk = w.emit_bcast(lse[2], &qk_ty);
    let dp_sub = w.emit_binf(Opcode::SubF, dp_tgt, d_qk, &qk_ty);
    let ds_eff = w.emit_binf(Opcode::MulF, p_eff, dp_sub, &qk_ty);
    let dst = w.emit_permute(ds_eff, &[1, 0], &qk_ty);
    let dst_m = to_mma(w, dst, ctx.qk_tag, &[ctx.td_l, ctx.td_l]);
    let dk_next = w.emit_mmaf(dst_m, tq_m, accs[0], &acc_ty);
    vec![dk_next, dv_next, t_v]
}

fn slow_qsub(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ss: &SlowState,
    blk: [u64; 6],
    qsub: u64,
    qit: &[u64],
) -> Vec<u64> {
    let [qb_off, cnt_b, q0_blk, q1_blk, k_mult_1k, h_sq] = blk;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let m_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    let qs_off = w.emit_muli(qsub, ctx.td_s, &i32_0d);
    let q0 = w.emit_addi(q0_blk, qs_off, &i32_0d);
    let (tq_m, tdo_m, t_do) = qdo_1d(w, ctx, h_sq, q0, q1_blk, qit[2]);
    let sm_res = w.emit_for(
        ctx.c0,
        cnt_b,
        ctx.c1,
        &[
            (ss.neg_inf_m, m_ty.clone()),
            (ss.zero_m, m_ty.clone()),
            (ss.zero_m, m_ty),
            (t_do, WireType::Token),
        ],
        |w, sb, sit| slow_smsel(w, ctx, ss, [qb_off, q0, q1_blk, tq_m, tdo_m], sb, sit),
    );
    let (m_safe_f, inv_l_m, d_m) = finish_lse(w, sm_res[0], sm_res[1], sm_res[2], ctx.td_l);
    slow_tgt(
        w,
        ctx,
        ss,
        [q0, q1_blk, tq_m, tdo_m, k_mult_1k],
        [m_safe_f, inv_l_m, d_m],
        [qit[0], qit[1], sm_res[3]],
    )
}

fn slow_hloop(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ss: &SlowState,
    blk: [u64; 6],
    ait: &[u64],
) -> Vec<u64> {
    let [qb_off, cnt_b, q0_blk, q1_blk, n_qsub, k_mult_1k] = blk;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    w.emit_for(
        ss.h_lo,
        ss.h_hi,
        ctx.c1,
        &[
            (ait[0], acc_ty.clone()),
            (ait[1], acc_ty.clone()),
            (ait[2], WireType::Token),
        ],
        |w, h, hit| {
            let h_sq = w.emit_muli(h, ctx.sq_v, &i32_0d);
            w.emit_for(
                ctx.c0,
                n_qsub,
                ctx.c1,
                &[
                    (hit[0], acc_ty.clone()),
                    (hit[1], acc_ty.clone()),
                    (hit[2], WireType::Token),
                ],
                |w, qsub, qit| {
                    slow_qsub(
                        w,
                        ctx,
                        ss,
                        [qb_off, cnt_b, q0_blk, q1_blk, k_mult_1k, h_sq],
                        qsub,
                        qit,
                    )
                },
            )
        },
    )
}

fn slow_qblk(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ss: &SlowState,
    q_blk: u64,
    qbit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());
    let row_1k_ty = WireType::Tile(TypeTag::F32, vec![1, ctx.td_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);

    let (cnt_raw, t_c) = read_i32(w, ctx.cnt_buf as u64, q_blk, qbit[2]);
    let cnt_b = w.emit_mini(cnt_raw, ctx.selk_v, &i32_0d);
    let qb_off = w.emit_muli(q_blk, ctx.selk_v, &i32_0d);
    let mult_res = w.emit_for(
        ctx.c0,
        cnt_b,
        ctx.c1,
        &[(ss.zero_1k, row_1k_ty), (t_c, WireType::Token)],
        |w, sb, mit| slow_mult(w, ctx, ss, qb_off, sb, mit),
    );
    let max_m = w.emit_reduce(mult_res[0], 1, &[1], ReduceOp::Max, DType::F32);
    let max_0d = w.emit_reshape(max_m, &f32_0d);
    let zero_f = w.const_f32(0.0);
    let max_pos = w.emit_cmpf(wire::PRED_GT, max_0d, zero_f, &[]);
    let any_hit = w.emit_select(max_pos, ctx.c1, ctx.c0, &i32_0d);
    let q0_blk = w.emit_muli(q_blk, ctx.bs_v, &i32_0d);
    let q1_cand = w.emit_addi(q0_blk, ctx.bs_v, &i32_0d);
    let q1_blk = w.emit_mini(q1_cand, ctx.sq_v, &i32_0d);
    let n_qsub = span_sub(w, q0_blk, q1_blk, ctx);
    let d_out = w.emit_for(
        ctx.c0,
        any_hit,
        ctx.c1,
        &[
            (qbit[0], acc_ty.clone()),
            (qbit[1], acc_ty),
            (mult_res[1], WireType::Token),
        ],
        |w, _, ait| {
            slow_hloop(
                w,
                ctx,
                ss,
                [qb_off, cnt_b, q0_blk, q1_blk, n_qsub, mult_res[0]],
                ait,
            )
        },
    );
    vec![d_out[0], d_out[1], d_out[2]]
}

pub(super) fn dkv_slow(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    run: &DkvRun,
    acc0: u64,
    t_in: u64,
) -> (u64, u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let qb_start = w.emit_divi(run.qi_start, ctx.bs_v, wire::ROUND_ZERO, &i32_0d);
    let n_qb = w.emit_divi(ctx.sq_v, ctx.bs_v, wire::ROUND_POSINF, &i32_0d);
    let ss = SlowState {
        kv0: run.kv0,
        kvh: run.kvh,
        pid_x: run.pid_x,
        kvh_sk: run.kvh_sk,
        h_lo: run.h_lo,
        h_hi: run.h_hi,
        zero_1k: w.zero_tile(DType::F32, &[1, ctx.td_l]),
        neg_inf_m: w.splat_f32(f32::NEG_INFINITY, &[ctx.td_l, 1]),
        zero_m: w.splat_f32(0.0, &[ctx.td_l, 1]),
    };
    let qb_loop = w.emit_for(
        qb_start,
        n_qb,
        ctx.c1,
        &[
            (acc0, acc_ty.clone()),
            (acc0, acc_ty),
            (t_in, WireType::Token),
        ],
        |w, q_blk, qbit| slow_qblk(w, ctx, &ss, q_blk, qbit),
    );
    (qb_loop[0], qb_loop[1], qb_loop[2])
}
