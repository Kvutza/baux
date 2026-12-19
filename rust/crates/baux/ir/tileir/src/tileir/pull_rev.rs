//! Reverse-indexed sparse `dK`/`dV` backward pass (`has_rev` CSR adjacency).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::DType;
use super::arith::to_mma;
use super::mem::read_i32;
use super::pool::WireType;
use super::pull_ctx::{DkvRun, PullCtx};
use super::pull_io::{load_kvt, make_pvr, mma_tile, perm_mma, read_pvr, split_slice};
use super::pull_mask::rect_mask;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct RevState {
    k_m: u64,
    v_m: u64,
    kv0: u64,
    h_lo: u64,
    h_hi: u64,
    pid_y: u64,
    td: u32,
    split_h: bool,
}

fn rev_pt(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    rs: &RevState,
    ql: [u64; 4],
    q0_blk: Option<u64>,
) -> u64 {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let qt_m = perm_mma(w, ctx, ql[0], ctx.q_dt, ctx.qk_tag);
    let z_st = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let st_raw = w.emit_mmaf(rs.k_m, qt_m, z_st, &qk_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, ctx.td_l]);
    let st_ij = w.emit_binf(Opcode::MulF, st_raw, qk_sc, &qk_ty);
    let lse_t = w.emit_bcast(ql[1], &qk_ty);
    let st_sub = w.emit_binf(Opcode::SubF, st_ij, lse_t, &qk_ty);
    let pt_unw = w.emit_unaryf(Opcode::Exp2, st_sub, &qk_ty);
    let mask0 = rect_mask(
        w,
        ctx,
        (ql[2], ql[3], ctx.td_l),
        (rs.kv0, ctx.sk_v, ctx.td_l),
        true,
    );
    let mask_t = if let Some(q0b) = q0_blk {
        let i32_1c = WireType::Tile(TypeTag::I32, vec![1, ctx.td_l]);
        let i1_qk = WireType::Tile(TypeTag::I1, vec![ctx.td_l, ctx.td_l]);
        let ic = w.emit_iota(ctx.td_l);
        let q_rel = w.emit_reshape(ic, &i32_1c);
        let q0_1c = w.bcast_scalar(ql[2], TypeTag::I32, &[1, ctx.td_l]);
        let offs_q = w.emit_addi(q0_1c, q_rel, &i32_1c);
        let qb_1c = w.bcast_scalar(q0b, TypeTag::I32, &[1, ctx.td_l]);
        let ge_1c = w.emit_cmpi(wire::PRED_GE, offs_q, qb_1c, &[1, ctx.td_l]);
        let ge_qb = w.emit_bcast(ge_1c, &i1_qk);
        w.emit_andi(mask0, ge_qb, &i1_qk)
    } else {
        mask0
    };
    let z_p = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    w.emit_select(mask_t, pt_unw, z_p, &qk_ty)
}

fn rev_qstep(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    rs: &RevState,
    q_info: [u64; 5],
    q0_blk: Option<u64>,
    accs: [u64; 2],
) -> Vec<u64> {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let [h, qt, qbase, q1_blk, t_qb] = q_info;
    let q_dims = [ctx.h_safe, ctx.sq_v, ctx.d_v];
    let (tq_raw, _) = load_kvt(w, ctx, ctx.q_buf, ctx.q_dt, q_dims, [h, qt, ctx.c0], t_qb);
    let pv_lse = make_pvr(w, ctx, 9, ctx.h_safe, ctx.sq_v, ctx.td_l);
    let (lse_r, _) = read_pvr(w, ctx, pv_lse, h, qt, ctx.td_l, t_qb);
    let pt = rev_pt(w, ctx, rs, [tq_raw, lse_r, qbase, q1_blk], q0_blk);
    let (tdo_raw, _) = load_kvt(w, ctx, ctx.do_buf, ctx.do_dt, q_dims, [h, qt, ctx.c0], t_qb);
    let pv_d = make_pvr(w, ctx, 10, ctx.h_safe, ctx.sq_v, ctx.td_l);
    let (d_r, _) = read_pvr(w, ctx, pv_d, h, qt, ctx.td_l, t_qb);
    let tdo_m = mma_tile(w, ctx, tdo_raw, ctx.do_dt, ctx.dov_tag);
    let pt_m = to_mma(w, pt, ctx.dov_tag, &[ctx.td_l, ctx.td_l]);
    let dv_next = w.emit_mmaf(pt_m, tdo_m, accs[1], &acc_ty);
    let dot_m = perm_mma(w, ctx, tdo_raw, ctx.do_dt, ctx.dov_tag);
    let z_dp = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let dpt_ij = w.emit_mmaf(rs.v_m, dot_m, z_dp, &qk_ty);
    let d_t = w.emit_bcast(d_r, &qk_ty);
    let dpt_sub = w.emit_binf(Opcode::SubF, dpt_ij, d_t, &qk_ty);
    let dst = w.emit_binf(Opcode::MulF, pt, dpt_sub, &qk_ty);
    let dst_m = to_mma(w, dst, ctx.qk_tag, &[ctx.td_l, ctx.td_l]);
    let (tq_r2, _) = load_kvt(w, ctx, ctx.q_buf, ctx.q_dt, q_dims, [h, qt, ctx.c0], t_qb);
    let tq_m = mma_tile(w, ctx, tq_r2, ctx.q_dt, ctx.qk_tag);
    let dk_next = w.emit_mmaf(dst_m, tq_m, accs[0], &acc_ty);
    vec![dk_next, dv_next]
}

fn rev_runh(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    rs: &RevState,
    h: u64,
    blk: [u64; 5],
    accs: [u64; 2],
) -> Vec<u64> {
    let [qt_lo, qt_hi, q1_blk, qb_2d, t_qb] = blk;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    w.emit_for(
        qt_lo,
        qt_hi,
        ctx.c1,
        &[(accs[0], acc_ty.clone()), (accs[1], acc_ty)],
        |w, qt, qit| {
            let qbase = w.emit_muli(qt, ctx.td_s, &i32_0d);
            rev_qstep(
                w,
                ctx,
                rs,
                [h, qt, qbase, q1_blk, t_qb],
                Some(qb_2d),
                [qit[0], qit[1]],
            )
        },
    )
}

fn rev_entry(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    rs: &RevState,
    ei: u64,
    t_r1: u64,
    eit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let (q_blk, t_qb) = read_i32(w, 12, ei, t_r1);
    if rs.split_h && rs.td == 64 {
        let qbase = w.emit_muli(q_blk, ctx.td_s, &i32_0d);
        let q1_cand = w.emit_addi(qbase, ctx.td_s, &i32_0d);
        let q1_blk = w.emit_mini(q1_cand, ctx.sq_v, &i32_0d);
        return rev_qstep(
            w,
            ctx,
            rs,
            [rs.pid_y, q_blk, qbase, q1_blk, t_qb],
            None,
            [eit[0], eit[1]],
        );
    }
    let q0_blk = w.emit_muli(q_blk, ctx.bs_v, &i32_0d);
    let q1_cand = w.emit_addi(q0_blk, ctx.bs_v, &i32_0d);
    let q1_blk = w.emit_mini(q1_cand, ctx.sq_v, &i32_0d);
    let qt_lo = w.emit_divi(q0_blk, ctx.td_s, wire::ROUND_ZERO, &i32_0d);
    let qt_hi_raw = w.emit_divi(q1_blk, ctx.td_s, wire::ROUND_POSINF, &i32_0d);
    let q_ne = w.emit_cmpi(wire::PRED_LT, q0_blk, q1_blk, &[]);
    let qt_hi = w.emit_select(q_ne, qt_hi_raw, qt_lo, &i32_0d);
    let blk = [qt_lo, qt_hi, q1_blk, q0_blk, t_qb];
    if rs.split_h {
        rev_runh(w, ctx, rs, rs.pid_y, blk, [eit[0], eit[1]])
    } else {
        w.emit_for(
            rs.h_lo,
            rs.h_hi,
            ctx.c1,
            &[(eit[0], acc_ty.clone()), (eit[1], acc_ty)],
            |w, h, hit| rev_runh(w, ctx, rs, h, blk, [hit[0], hit[1]]),
        )
    }
}

pub(super) fn dkv_rev(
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
    let kv_blk = w.emit_divi(run.kv0, ctx.bs_v, wire::ROUND_ZERO, &i32_0d);
    let kv_blk1 = w.emit_addi(kv_blk, ctx.c1, &i32_0d);
    let (r0, t_r0) = read_i32(w, 11, kv_blk, t_v);
    let (r1, t_r1) = read_i32(w, 11, kv_blk1, t_r0);
    let (e_lo, e_hi) = if run.split.has_q() {
        split_slice(w, ctx, (r0, r1), run.dkh_v.unwrap(), run.pid_z)
    } else {
        (r0, r1)
    };
    let rs = RevState {
        k_m,
        v_m,
        kv0: run.kv0,
        h_lo: run.h_lo,
        h_hi: run.h_hi,
        pid_y: run.pid_y,
        td: run.td,
        split_h: run.split.has_h(),
    };
    let rev_loop = w.emit_for(
        e_lo,
        e_hi,
        ctx.c1,
        &[(acc0, acc_ty.clone()), (acc0, acc_ty)],
        |w, ei, eit| rev_entry(w, ctx, &rs, ei, t_r1, eit),
    );
    (rev_loop[0], rev_loop[1], t_r1)
}
