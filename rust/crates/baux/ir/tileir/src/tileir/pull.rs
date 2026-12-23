//! Top-level `Pattern::SparseAttnPull` backward dispatcher (`dQ` and
//! `dK`/`dV`).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, Dim, KernelSpec, Pattern, Shape};
use super::arith::dim_val;
use super::grid::pull_outer;
use super::pool::WireType;
use super::pull_ctx::{DkvRun, PullCtx, PullFlags};
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;
use super::{pull_dkv, pull_dq, pull_dqslow, pull_io, pull_lse, pull_rev, pull_slow};

fn pull_flags(spec: &KernelSpec) -> (PullFlags, Option<Dim>) {
    let Pattern::SparseAttnPull {
        heads,
        kv_heads,
        sel_buf,
        cnt_buf,
        dk_buf,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected SparseAttnPull");
    };
    let dense = *sel_buf == *cnt_buf && spec.bufs.len() >= 10;
    let has_lse = !dense && spec.bufs.len() >= 11;
    let has_rev = has_lse && spec.bufs.len() >= 13;
    let dk_dim = match spec.bufs[*dk_buf].shape {
        Shape::BatchedMat(d0, _, _) => Some(d0),
        _ => None,
    };
    let split = if dk_dim
        .is_some_and(|d0| !d0.same_in(*heads, &spec.dims) && !d0.same_in(*kv_heads, &spec.dims))
    {
        super::pull_ctx::PullSplit::Query
    } else if dk_dim
        .is_some_and(|d0| d0.same_in(*heads, &spec.dims) && !heads.same_in(*kv_heads, &spec.dims))
    {
        super::pull_ctx::PullSplit::Head
    } else {
        super::pull_ctx::PullSplit::None
    };
    (
        PullFlags {
            dense,
            has_lse,
            has_rev,
            split,
        },
        dk_dim,
    )
}

fn dq_body(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    fl: &PullFlags,
    ids: [u64; 4],
    dq_out: (usize, DType),
    t_in: u64,
) -> Vec<u64> {
    let [pid_x, pid_y, q0, kvh] = ids;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let kv_base_s = w.emit_muli(kvh, ctx.sk_v, &i32_0d);
    let q_dims = [ctx.h_safe, ctx.sq_v, ctx.d_v];
    let (tq_raw, t_q) = pull_io::load_kvt(
        w,
        ctx,
        ctx.q_buf,
        ctx.q_dt,
        q_dims,
        [pid_y, pid_x, ctx.c0],
        t_in,
    );
    let (tdo_raw, t_do) = pull_io::load_kvt(
        w,
        ctx,
        ctx.do_buf,
        ctx.do_dt,
        q_dims,
        [pid_y, pid_x, ctx.c0],
        t_q,
    );
    let tq_m = pull_io::mma_tile(w, ctx, tq_raw, ctx.q_dt, ctx.qk_tag);
    let tdo_m = pull_io::mma_tile(w, ctx, tdo_raw, ctx.do_dt, ctx.dov_tag);
    let acc0 = w.zero_tile(DType::F32, &[ctx.td_l, ctx.dt_l]);

    let (dq_acc, t_done) = if fl.dense {
        pull_dq::dq_dense(w, ctx, ids, (tq_m, tdo_m), acc0, t_do)
    } else if fl.has_lse {
        pull_dq::dq_lse(w, ctx, ids, (tq_m, tdo_m), acc0, t_do)
    } else {
        pull_dqslow::dq_slow(w, ctx, q0, kv_base_s, (tq_m, tdo_m), acc0, t_do)
    };
    let scale_qd = w.bcast_scalar(ctx.scale_s, TypeTag::F32, &[ctx.td_l, ctx.dt_l]);
    let dq_scaled = w.emit_binf(Opcode::MulF, dq_acc, scale_qd, &acc_ty);
    let tok_out = pull_io::store_kvt(
        w,
        ctx,
        dq_out,
        dq_scaled,
        q_dims,
        [pid_y, pid_x, ctx.c0],
        t_done,
    );
    vec![tok_out]
}

fn pull_dq(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid: (u64, u64), tok0: u64, td: u32) {
    let Pattern::SparseAttnPull { dq_buf, .. } = &spec.pattern else {
        return;
    };
    let (fl, _) = pull_flags(spec);
    let ctx = pull_io::pull_init(w, spec, td, fl.dense, fl.has_lse);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let y_kvh = w.emit_muli(pid.1, ctx.kvh_v, &i32_0d);
    let kvh = w.emit_divi(y_kvh, ctx.h_safe, wire::ROUND_ZERO, &i32_0d);
    let q0 = w.emit_muli(pid.0, ctx.td_s, &i32_0d);
    let active_q = w.emit_cmpi(wire::PRED_LT, q0, ctx.sq_v, &[]);
    let active_h = w.emit_cmpi(wire::PRED_LT, pid.1, ctx.h_v, &[]);
    let active = w.emit_andi(active_q, active_h, &WireType::Tile(TypeTag::I1, Vec::new()));
    let trip = w.emit_select(active, ctx.c1, ctx.c0, &i32_0d);
    let dq_out = (*dq_buf, spec.bufs[*dq_buf].dtype);
    let _ = w.emit_for(
        ctx.c0,
        trip,
        ctx.c1,
        &[(tok0, WireType::Token)],
        |w, _, it| dq_body(w, &ctx, &fl, [pid.0, pid.1, q0, kvh], dq_out, it[0]),
    );
}

fn dkv_hrange(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    split_h: bool,
    pid_y: u64,
    kvh: u64,
) -> (u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    if split_h {
        return (pid_y, w.emit_addi(pid_y, ctx.c1, &i32_0d));
    }
    let kvh_m1 = w.emit_subi(ctx.kvh_v, ctx.c1, &i32_0d);
    let kh_prod = w.emit_muli(kvh, ctx.h_v, &i32_0d);
    let kh_num = w.emit_addi(kh_prod, kvh_m1, &i32_0d);
    let lo = w.emit_divi(kh_num, ctx.kvh_v, wire::ROUND_ZERO, &i32_0d);
    let kvh_p1 = w.emit_addi(kvh, ctx.c1, &i32_0d);
    let kp_prod = w.emit_muli(kvh_p1, ctx.h_v, &i32_0d);
    let kp_num = w.emit_addi(kp_prod, kvh_m1, &i32_0d);
    let hi_raw = w.emit_divi(kp_num, ctx.kvh_v, wire::ROUND_ZERO, &i32_0d);
    (lo, w.emit_mini(ctx.h_v, hi_raw, &i32_0d))
}

fn dkv_outh(w: &mut BodyWriter<'_>, ctx: &PullCtx, run: &DkvRun) -> (u64, u64) {
    match run.split {
        super::pull_ctx::PullSplit::None => return (ctx.kvh_v, run.kvh),
        super::pull_ctx::PullSplit::Head => return (ctx.h_safe, run.pid_y),
        super::pull_ctx::PullSplit::Query => {}
    }
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let dkh_v = run.dkh_v.unwrap();
    let sq_raw = w.emit_divi(dkh_v, ctx.h_safe, wire::ROUND_ZERO, &i32_0d);
    let sq_gt0 = w.emit_cmpi(wire::PRED_GT, sq_raw, ctx.c0, &[]);
    let sq_parts = w.emit_select(sq_gt0, sq_raw, ctx.c1, &i32_0d);
    let gqa_raw = w.emit_divi(ctx.h_safe, ctx.kvh_v, wire::ROUND_ZERO, &i32_0d);
    let gqa_gt0 = w.emit_cmpi(wire::PRED_GT, gqa_raw, ctx.c0, &[]);
    let gqa_r = w.emit_select(gqa_gt0, gqa_raw, ctx.c1, &i32_0d);
    let sp = w.emit_subi(run.pid_z, ctx.c1, &i32_0d);
    let kv_base = w.emit_muli(run.kvh, gqa_r, &i32_0d);
    let loc_h = w.emit_subi(run.pid_y, kv_base, &i32_0d);
    let sp_gqa = w.emit_muli(sq_parts, gqa_r, &i32_0d);
    let kv_o = w.emit_muli(run.kvh, sp_gqa, &i32_0d);
    let sp_o = w.emit_muli(sp, gqa_r, &i32_0d);
    let kv_sp = w.emit_addi(kv_o, sp_o, &i32_0d);
    (dkh_v, w.emit_addi(kv_sp, loc_h, &i32_0d))
}

fn dkv_body(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    ctx: &PullCtx,
    fl: &PullFlags,
    run: &DkvRun,
    t_in: u64,
) -> Vec<u64> {
    let Pattern::SparseAttnPull { dk_buf, dv_buf, .. } = &spec.pattern else {
        unreachable!("expected SparseAttnPull");
    };
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.dt_l]);
    let acc0 = w.zero_tile(DType::F32, &[ctx.td_l, ctx.dt_l]);
    let (dk_acc, dv_acc, tok_end) = if fl.dense {
        pull_dkv::dkv_dense(w, ctx, run, acc0, t_in)
    } else if fl.has_rev {
        pull_rev::dkv_rev(w, ctx, run, acc0, t_in)
    } else if fl.has_lse {
        pull_lse::dkv_lse(w, ctx, run, acc0, t_in)
    } else {
        pull_slow::dkv_slow(w, ctx, run, acc0, t_in)
    };
    let scale_qd = w.bcast_scalar(ctx.scale_s, TypeTag::F32, &[ctx.td_l, ctx.dt_l]);
    let dk_scaled = w.emit_binf(Opcode::MulF, dk_acc, scale_qd, &acc_ty);
    let (out_h_dim, out_h_idx) = dkv_outh(w, ctx, run);
    let out_dims = [out_h_dim, ctx.sk_v, ctx.d_v];
    let out_idx = [out_h_idx, run.pid_x, ctx.c0];
    let t_dk = pull_io::store_kvt(
        w,
        ctx,
        (*dk_buf, spec.bufs[*dk_buf].dtype),
        dk_scaled,
        out_dims,
        out_idx,
        tok_end,
    );
    let t_dv = pull_io::store_kvt(
        w,
        ctx,
        (*dv_buf, spec.bufs[*dv_buf].dtype),
        dv_acc,
        out_dims,
        out_idx,
        t_dk,
    );
    vec![t_dv]
}

fn pull_dkv(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid: [u64; 3], tok0: u64, td: u32) {
    let (fl, dk_dim) = pull_flags(spec);
    let ctx = pull_io::pull_init(w, spec, td, fl.dense, fl.has_lse);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let kv0 = w.emit_muli(pid[0], ctx.td_s, &i32_0d);
    let kvh = if fl.split.has_h() {
        let y_kvh = w.emit_muli(pid[1], ctx.kvh_v, &i32_0d);
        w.emit_divi(y_kvh, ctx.h_safe, wire::ROUND_ZERO, &i32_0d)
    } else {
        pid[1]
    };
    let active_kv = w.emit_cmpi(wire::PRED_LT, kv0, ctx.sk_v, &[]);
    let active_kvh = if fl.split.has_h() {
        w.emit_cmpi(wire::PRED_LT, pid[1], ctx.h_v, &[])
    } else {
        w.emit_cmpi(wire::PRED_LT, kvh, ctx.kvh_v, &[])
    };
    let active = w.emit_andi(
        active_kv,
        active_kvh,
        &WireType::Tile(TypeTag::I1, Vec::new()),
    );
    let trip = w.emit_select(active, ctx.c1, ctx.c0, &i32_0d);
    let dkh_v = if fl.split.has_q() {
        dk_dim.map(|d| dim_val(w, spec, d))
    } else {
        None
    };
    let _ = w.emit_for(
        ctx.c0,
        trip,
        ctx.c1,
        &[(tok0, WireType::Token)],
        |w, _, it| {
            let kvh_sk = w.emit_muli(kvh, ctx.sk_v, &i32_0d);
            let (h_lo, h_hi) = dkv_hrange(w, &ctx, fl.split.has_h(), pid[1], kvh);
            let qi_start = if ctx.mask.masked() {
                let dk_sq = w.emit_subi(ctx.sq_v, ctx.sk_v, &i32_0d);
                let s = w.emit_addi(kv0, dk_sq, &i32_0d);
                let s_gt0 = w.emit_cmpi(wire::PRED_GT, s, ctx.c0, &[]);
                w.emit_select(s_gt0, s, ctx.c0, &i32_0d)
            } else {
                ctx.c0
            };
            let run = DkvRun {
                pid_x: pid[0],
                pid_y: pid[1],
                pid_z: pid[2],
                kvh,
                kv0,
                kvh_sk,
                h_lo,
                h_hi,
                qi_start,
                dkh_v,
                td,
                split: fl.split,
            };
            dkv_body(w, spec, &ctx, &fl, &run, it[0])
        },
    );
}

pub(super) fn emit_pull(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    pid_y: u64,
    pid_z: u64,
    tok0: u64,
) {
    let td = pull_outer(spec);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let is_dq = w.emit_cmpi(wire::PRED_EQ, pid_z, c0, &[]);
    let trip_dq = w.emit_select(is_dq, c1, c0, &i32_0d);
    let _ = w.emit_for(c0, trip_dq, c1, &[], |w, _, _| {
        pull_dq(w, spec, (pid_x, pid_y), tok0, td);
        Vec::new()
    });
    let is_dkv = w.emit_cmpi(wire::PRED_GT, pid_z, c0, &[]);
    let trip_dkv = w.emit_select(is_dkv, c1, c0, &i32_0d);
    let _ = w.emit_for(c0, trip_dkv, c1, &[], |w, _, _| {
        pull_dkv(w, spec, [pid_x, pid_y, pid_z], tok0, td);
        Vec::new()
    });
}
