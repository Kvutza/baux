//! Precomputed-LSE sparse `dK`/`dV` backward pass (16-wide selection filter).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, ReduceOp};
use super::arith::to_mma;
use super::mem::read_i32;
use super::pool::WireType;
use super::pull_ctx::{DkvRun, PullCtx};
use super::pull_io::{load_kvt, make_pvr, mma_tile, perm_mma, read_pvr, split_slice};
use super::pull_mask::{load_raw1d, load_vec1d, rect_mask};
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct LseState {
    k_m: u64,
    v_m: u64,
    kv0: u64,
    h_lo: u64,
    h_hi: u64,
}

fn lse_multstep(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ls: &LseState,
    qb_off: u64,
    sb: u64,
    mit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_1k = WireType::Tile(TypeTag::I32, vec![1, ctx.td_l]);
    let i1_1k = WireType::Tile(TypeTag::I1, vec![1, ctx.td_l]);
    let row_1k_ty = WireType::Tile(TypeTag::F32, vec![1, ctx.td_l]);
    let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
    let (blk, t_s) = read_i32(w, ctx.sel_buf as u64, s_pos, mit[1]);
    let bs_b = w.emit_muli(blk, ctx.bs_v, &i32_0d);
    let be_cand = w.emit_addi(bs_b, ctx.bs_v, &i32_0d);
    let be_b = w.emit_mini(be_cand, ctx.sk_v, &i32_0d);
    let iota_d = w.emit_iota(ctx.td_l);
    let iota_k1 = w.emit_reshape(iota_d, &i32_1k);
    let kv0_1k = w.bcast_scalar(ls.kv0, TypeTag::I32, &[1, ctx.td_l]);
    let kj_1k = w.emit_addi(kv0_1k, iota_k1, &i32_1k);
    let bs_1k = w.bcast_scalar(bs_b, TypeTag::I32, &[1, ctx.td_l]);
    let ge_bs = w.emit_cmpi(wire::PRED_GE, kj_1k, bs_1k, &[1, ctx.td_l]);
    let be_1k = w.bcast_scalar(be_b, TypeTag::I32, &[1, ctx.td_l]);
    let lt_be = w.emit_cmpi(wire::PRED_LT, kj_1k, be_1k, &[1, ctx.td_l]);
    let in_b = w.emit_andi(ge_bs, lt_be, &i1_1k);
    let one_1k = w.splat_f32(1.0, &[1, ctx.td_l]);
    let zero_1k = w.zero_tile(DType::F32, &[1, ctx.td_l]);
    let inc = w.emit_select(in_b, one_1k, zero_1k, &row_1k_ty);
    vec![w.emit_binf(Opcode::AddF, mit[0], inc, &row_1k_ty), t_s]
}

fn lse_qload(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    q_info: [u64; 5],
    tok: u64,
) -> (u64, u64) {
    let [h, qt, q0, q1_blk, h_sq] = q_info;
    if ctx.fast_tma {
        let q_dims = [ctx.h_safe, ctx.sq_v, ctx.d_v];
        load_kvt(w, ctx, buf, dt, q_dims, [h, qt, ctx.c0], tok)
    } else {
        load_raw1d(w, ctx, buf, dt, (q0, q1_blk, h_sq), tok)
    }
}

fn lse_rload(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    q_info: [u64; 5],
    pad_val: f32,
    tok: u64,
) -> (u64, u64) {
    let [h, qt, q0, q1_blk, h_sq] = q_info;
    if ctx.fast_tma {
        let pv = make_pvr(w, ctx, buf, ctx.h_safe, ctx.sq_v, ctx.td_l);
        read_pvr(w, ctx, pv, h, qt, ctx.td_l, tok)
    } else {
        load_vec1d(w, buf, (q0, q1_blk, h_sq), ctx.td_l, pad_val, tok)
    }
}

fn lse_mask(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ls: &LseState,
    q_pos: u64,
    qbase: u64,
    q0_blk: u64,
    q1_blk: u64,
) -> u64 {
    let i32_1c = WireType::Tile(TypeTag::I32, vec![1, ctx.td_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![ctx.td_l, ctx.td_l]);
    let mask0 = rect_mask(
        w,
        ctx,
        (q_pos, q1_blk, ctx.td_l),
        (ls.kv0, ctx.sk_v, ctx.td_l),
        true,
    );
    if !ctx.fast_tma {
        return mask0;
    }
    let ic = w.emit_iota(ctx.td_l);
    let c_rel = w.emit_reshape(ic, &i32_1c);
    let q0_1c = w.bcast_scalar(qbase, TypeTag::I32, &[1, ctx.td_l]);
    let offs_q = w.emit_addi(q0_1c, c_rel, &i32_1c);
    let qb_1c = w.bcast_scalar(q0_blk, TypeTag::I32, &[1, ctx.td_l]);
    let ge_1c = w.emit_cmpi(wire::PRED_GE, offs_q, qb_1c, &[1, ctx.td_l]);
    let ge_qb = w.emit_bcast(ge_1c, &i1_qk);
    w.emit_andi(mask0, ge_qb, &i1_qk)
}

fn lse_pt(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ls: &LseState,
    blk: [u64; 6],
    tok: u64,
) -> (u64, u64) {
    let [h, qt, q1_blk, q0_blk, k_mult_col, h_sq] = blk;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let qbase = w.emit_muli(qt, ctx.td_s, &i32_0d);
    let q_pos = if ctx.fast_tma {
        qbase
    } else {
        w.emit_addi(q0_blk, qbase, &i32_0d)
    };
    let q_info = [h, qt, q_pos, q1_blk, h_sq];
    let (tq_raw, t_q) = lse_qload(w, ctx, ctx.q_buf, ctx.q_dt, q_info, tok);
    let (lse_r, t_l1) = lse_rload(w, ctx, 9, q_info, 1.0e30, t_q);
    let qt_m = perm_mma(w, ctx, tq_raw, ctx.q_dt, ctx.qk_tag);
    let z_st = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let st_raw = w.emit_mmaf(ls.k_m, qt_m, z_st, &qk_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, ctx.td_l]);
    let st_ij = w.emit_binf(Opcode::MulF, st_raw, qk_sc, &qk_ty);
    let lse_t = w.emit_bcast(lse_r, &qk_ty);
    let st_sub = w.emit_binf(Opcode::SubF, st_ij, lse_t, &qk_ty);
    let pt_unw = w.emit_unaryf(Opcode::Exp2, st_sub, &qk_ty);
    let km_2d = w.emit_bcast(k_mult_col, &qk_ty);
    let pt_mul = w.emit_binf(Opcode::MulF, pt_unw, km_2d, &qk_ty);
    let mask_t = lse_mask(w, ctx, ls, q_pos, qbase, q0_blk, q1_blk);
    let z_p = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    (w.emit_select(mask_t, pt_mul, z_p, &qk_ty), t_l1)
}

fn lse_dk(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ls: &LseState,
    q_info: [u64; 5],
    vals: [u64; 4],
) -> (u64, u64) {
    let [pt, tdo_raw, dk_prev, t_do] = vals;
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let dot_m = perm_mma(w, ctx, tdo_raw, ctx.do_dt, ctx.dov_tag);
    let z_dp = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let dpt_ij = w.emit_mmaf(ls.v_m, dot_m, z_dp, &qk_ty);
    let (d_r, t_l2) = lse_rload(w, ctx, 10, q_info, 0.0, t_do);
    let d_t = w.emit_bcast(d_r, &qk_ty);
    let dpt_sub = w.emit_binf(Opcode::SubF, dpt_ij, d_t, &qk_ty);
    let dst = w.emit_binf(Opcode::MulF, pt, dpt_sub, &qk_ty);
    let dst_m = to_mma(w, dst, ctx.qk_tag, &[ctx.td_l, ctx.td_l]);
    let (tq_r2, t_q2) = lse_qload(w, ctx, ctx.q_buf, ctx.q_dt, q_info, t_l2);
    let tq_m = mma_tile(w, ctx, tq_r2, ctx.q_dt, ctx.qk_tag);
    (w.emit_mmaf(dst_m, tq_m, dk_prev, &acc_ty), t_q2)
}

fn lse_qstep(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ls: &LseState,
    blk: [u64; 6],
    qit: &[u64],
) -> Vec<u64> {
    let [h, qt, q1_blk, q0_blk, _, h_sq] = blk;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let qbase = w.emit_muli(qt, ctx.td_s, &i32_0d);
    let q_pos = if ctx.fast_tma {
        qbase
    } else {
        w.emit_addi(q0_blk, qbase, &i32_0d)
    };
    let q_info = [h, qt, q_pos, q1_blk, h_sq];
    let (pt, t_l1) = lse_pt(w, ctx, ls, blk, qit[2]);
    let (tdo_raw, t_do) = lse_qload(w, ctx, ctx.do_buf, ctx.do_dt, q_info, t_l1);
    let tdo_m = mma_tile(w, ctx, tdo_raw, ctx.do_dt, ctx.dov_tag);
    let pt_m = to_mma(w, pt, ctx.dov_tag, &[ctx.td_l, ctx.td_l]);
    let dv_next = w.emit_mmaf(pt_m, tdo_m, qit[1], &acc_ty);
    let (dk_next, t_q2) = lse_dk(w, ctx, ls, q_info, [pt, tdo_raw, qit[0], t_do]);
    vec![dk_next, dv_next, t_q2]
}

fn lse_hloop(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ls: &LseState,
    qrange: [u64; 5],
    ait: &[u64],
) -> Vec<u64> {
    let [qt_lo, qt_hi, q1_blk, q0_blk, k_mult_col] = qrange;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    w.emit_for(
        ls.h_lo,
        ls.h_hi,
        ctx.c1,
        &[
            (ait[0], acc_ty.clone()),
            (ait[1], acc_ty.clone()),
            (ait[2], WireType::Token),
        ],
        |w, h, hit| {
            let h_sq = w.emit_muli(h, ctx.sq_v, &i32_0d);
            w.emit_for(
                qt_lo,
                qt_hi,
                ctx.c1,
                &[
                    (hit[0], acc_ty.clone()),
                    (hit[1], acc_ty.clone()),
                    (hit[2], WireType::Token),
                ],
                |w, qt, qit| lse_qstep(w, ctx, ls, [h, qt, q1_blk, q0_blk, k_mult_col, h_sq], qit),
            )
        },
    )
}

fn lse_qrange(w: &mut BodyWriter<'_>, ctx: &PullCtx, q_blk: u64) -> [u64; 4] {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let q0_blk = w.emit_muli(q_blk, ctx.bs_v, &i32_0d);
    let q1_cand = w.emit_addi(q0_blk, ctx.bs_v, &i32_0d);
    let q1_blk = w.emit_mini(q1_cand, ctx.sq_v, &i32_0d);
    if ctx.fast_tma {
        let qt_lo = w.emit_divi(q0_blk, ctx.td_s, wire::ROUND_ZERO, &i32_0d);
        let qt_hi_raw = w.emit_divi(q1_blk, ctx.td_s, wire::ROUND_POSINF, &i32_0d);
        let q_ne = w.emit_cmpi(wire::PRED_LT, q0_blk, q1_blk, &[]);
        let qt_hi = w.emit_select(q_ne, qt_hi_raw, qt_lo, &i32_0d);
        [qt_lo, qt_hi, q1_blk, q0_blk]
    } else {
        let q_span = w.emit_subi(q1_blk, q0_blk, &i32_0d);
        let qs_pos = w.emit_cmpi(wire::PRED_GT, q_span, ctx.c0, &[]);
        let qs_nn = w.emit_select(qs_pos, q_span, ctx.c0, &i32_0d);
        let n_qsub = w.emit_divi(qs_nn, ctx.td_s, wire::ROUND_POSINF, &i32_0d);
        [ctx.c0, n_qsub, q1_blk, q0_blk]
    }
}

fn lse_qblk(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    ls: &LseState,
    q_blk: u64,
    qbit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());
    let m_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    let row_1k_ty = WireType::Tile(TypeTag::F32, vec![1, ctx.td_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);

    let (cnt_raw, t_c) = read_i32(w, ctx.cnt_buf as u64, q_blk, qbit[2]);
    let cnt_b = w.emit_mini(cnt_raw, ctx.selk_v, &i32_0d);
    let qb_off = w.emit_muli(q_blk, ctx.selk_v, &i32_0d);
    let zero_1k = w.zero_tile(DType::F32, &[1, ctx.td_l]);
    let mult_res = w.emit_for(
        ctx.c0,
        cnt_b,
        ctx.c1,
        &[(zero_1k, row_1k_ty), (t_c, WireType::Token)],
        |w, sb, mit| lse_multstep(w, ctx, ls, qb_off, sb, mit),
    );
    let k_mult_col = w.emit_reshape(mult_res[0], &m_ty);
    let max_m = w.emit_reduce(mult_res[0], 1, &[1], ReduceOp::Max, DType::F32);
    let max_0d = w.emit_reshape(max_m, &f32_0d);
    let zero_f = w.const_f32(0.0);
    let max_pos = w.emit_cmpf(wire::PRED_GT, max_0d, zero_f, &[]);
    let any_hit = w.emit_select(max_pos, ctx.c1, ctx.c0, &i32_0d);
    let qr = lse_qrange(w, ctx, q_blk);
    let d_out = w.emit_for(
        ctx.c0,
        any_hit,
        ctx.c1,
        &[
            (qbit[0], acc_ty.clone()),
            (qbit[1], acc_ty),
            (mult_res[1], WireType::Token),
        ],
        |w, _, ait| lse_hloop(w, ctx, ls, [qr[0], qr[1], qr[2], qr[3], k_mult_col], ait),
    );
    vec![d_out[0], d_out[1], d_out[2]]
}

pub(super) fn dkv_lse(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    run: &DkvRun,
    acc0: u64,
    t_in: u64,
) -> (u64, u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let kv_dims = [ctx.kvh_v, ctx.sk_v, ctx.d_v];
    let (tk_r, t_k) = load_kvt(
        w,
        ctx,
        ctx.k_buf,
        ctx.k_dt,
        kv_dims,
        [run.kvh, run.pid_x, ctx.c0],
        t_in,
    );
    let (tv_r, t_v) = load_kvt(
        w,
        ctx,
        ctx.v_buf,
        ctx.v_dt,
        kv_dims,
        [run.kvh, run.pid_x, ctx.c0],
        t_k,
    );
    let k_m = mma_tile(w, ctx, tk_r, ctx.k_dt, ctx.qk_tag);
    let v_m = mma_tile(w, ctx, tv_r, ctx.v_dt, ctx.dov_tag);
    let qb_start = w.emit_divi(run.qi_start, ctx.bs_v, wire::ROUND_ZERO, &i32_0d);
    let n_qb = w.emit_divi(ctx.sq_v, ctx.bs_v, wire::ROUND_POSINF, &i32_0d);
    let (qb_lo, qb_hi) = if run.split.has_q() {
        split_slice(w, ctx, (qb_start, n_qb), run.dkh_v.unwrap(), run.pid_z)
    } else {
        (qb_start, n_qb)
    };
    let ls = LseState {
        k_m,
        v_m,
        kv0: run.kv0,
        h_lo: run.h_lo,
        h_hi: run.h_hi,
    };
    let qb_loop = w.emit_for(
        qb_lo,
        qb_hi,
        ctx.c1,
        &[
            (acc0, acc_ty.clone()),
            (acc0, acc_ty),
            (t_v, WireType::Token),
        ],
        |w, q_blk, qbit| lse_qblk(w, ctx, &ls, q_blk, qbit),
    );
    (qb_loop[0], qb_loop[1], qb_loop[2])
}
