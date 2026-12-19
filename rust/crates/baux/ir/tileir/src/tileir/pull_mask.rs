//! Masked 1D tile loads, causal/rectangular attention masks, and slow-path
//! steps.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, ReduceOp};
use super::arith::to_mma;
use super::pool::WireType;
use super::pull_ctx::PullCtx;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

fn raw1d_row(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    row0: u64,
    row_lim: u64,
    head_off: u64,
) -> (u64, u64) {
    let td_l = ctx.td_l;
    let i32_r = WireType::Tile(TypeTag::I32, vec![td_l, 1]);
    let ir = w.emit_iota(td_l);
    let r_i = w.emit_reshape(ir, &i32_r);
    let r0_r = w.bcast_scalar(row0, TypeTag::I32, &[td_l, 1]);
    let rows = w.emit_addi(r0_r, r_i, &i32_r);
    let rlim_r = w.bcast_scalar(row_lim, TypeTag::I32, &[td_l, 1]);
    let r_ok = w.emit_cmpi(wire::PRED_LT, rows, rlim_r, &[td_l, 1]);
    let h_r = w.bcast_scalar(head_off, TypeTag::I32, &[td_l, 1]);
    let r_abs = w.emit_addi(h_r, rows, &i32_r);
    let d_r = w.bcast_scalar(ctx.d_v, TypeTag::I32, &[td_l, 1]);
    (w.emit_muli(r_abs, d_r, &i32_r), r_ok)
}

pub(super) fn load_raw1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    rows: (u64, u64, u64),
    tok: u64,
) -> (u64, u64) {
    let (td_l, dt_l) = (ctx.td_l, ctx.dt_l);
    let i32_c = WireType::Tile(TypeTag::I32, vec![1, dt_l]);
    let i32_2d = WireType::Tile(TypeTag::I32, vec![td_l, dt_l]);
    let i1_2d = WireType::Tile(TypeTag::I1, vec![td_l, dt_l]);
    let (row_off, r_ok) = raw1d_row(w, ctx, rows.0, rows.1, rows.2);

    let ic = w.emit_iota(dt_l);
    let c_i = w.emit_reshape(ic, &i32_c);
    let d_c = w.bcast_scalar(ctx.d_v, TypeTag::I32, &[1, dt_l]);
    let c_ok = w.emit_cmpi(wire::PRED_LT, c_i, d_c, &[1, dt_l]);

    let row_2d = w.emit_bcast(row_off, &i32_2d);
    let col_2d = w.emit_bcast(c_i, &i32_2d);
    let idx = w.emit_addi(row_2d, col_2d, &i32_2d);
    let rok_2d = w.emit_bcast(r_ok, &i1_2d);
    let cok_2d = w.emit_bcast(c_ok, &i1_2d);
    let mask = w.emit_andi(rok_2d, cok_2d, &i1_2d);

    let tag = wire::dtype_tag(dt);
    let shape = [td_l, dt_l];
    let ptr_b = w.bcast_ptr(buf as u64, tag, &shape);
    let ptr = w.emit_offset(ptr_b, idx, &WireType::PtrTile(tag, shape.into()));
    let pad = w.zero_tile(dt, &shape);
    w.load_masked(ptr, mask, pad, tok, &WireType::Tile(tag, shape.into()))
}

pub(super) fn load_vec1d(
    w: &mut BodyWriter<'_>,
    buf: usize,
    rows: (u64, u64, u64),
    td_l: i64,
    pad_val: f32,
    tok: u64,
) -> (u64, u64) {
    let i32_c = WireType::Tile(TypeTag::I32, vec![1, td_l]);
    let f32_c = WireType::Tile(TypeTag::F32, vec![1, td_l]);
    let ic = w.emit_iota(td_l);
    let c_i = w.emit_reshape(ic, &i32_c);
    let r0_c = w.bcast_scalar(rows.0, TypeTag::I32, &[1, td_l]);
    let r_vals = w.emit_addi(r0_c, c_i, &i32_c);
    let rlim_c = w.bcast_scalar(rows.1, TypeTag::I32, &[1, td_l]);
    let mask = w.emit_cmpi(wire::PRED_LT, r_vals, rlim_c, &[1, td_l]);
    let h_c = w.bcast_scalar(rows.2, TypeTag::I32, &[1, td_l]);
    let idx = w.emit_addi(h_c, r_vals, &i32_c);
    let ptr_b = w.bcast_ptr(buf as u64, TypeTag::F32, &[1, td_l]);
    let ptr = w.emit_offset(ptr_b, idx, &WireType::PtrTile(TypeTag::F32, vec![1, td_l]));
    let pad = w.splat_f32(pad_val, &[1, td_l]);
    w.load_masked(ptr, mask, pad, tok, &f32_c)
}

fn load_t1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    rows: (u64, u64, u64),
    tok: u64,
) -> (u64, u64) {
    let (raw, tok1) = load_raw1d(w, ctx, buf, dt, rows, tok);
    (w.cast_f32(raw, dt, &[ctx.td_l, ctx.dt_l]), tok1)
}

pub(super) fn qdo_1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    h_sq: u64,
    q0: u64,
    q_lim: u64,
    tok: u64,
) -> (u64, u64, u64) {
    let (tq_f, t_q) = load_t1d(w, ctx, ctx.q_buf, ctx.q_dt, (q0, q_lim, h_sq), tok);
    let (tdo_f, t_do) = load_t1d(w, ctx, ctx.do_buf, ctx.do_dt, (q0, q_lim, h_sq), t_q);
    let tq_m = to_mma(w, tq_f, ctx.qk_tag, &[ctx.td_l, ctx.dt_l]);
    let tdo_m = to_mma(w, tdo_f, ctx.dov_tag, &[ctx.td_l, ctx.dt_l]);
    (tq_m, tdo_m, t_do)
}

pub(super) fn vdp_1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    k_span: (u64, u64, u64),
    tdo_m: u64,
    tok: u64,
) -> (u64, u64) {
    let (tv_f, t_v) = load_t1d(w, ctx, ctx.v_buf, ctx.v_dt, k_span, tok);
    let tv_t = w.emit_permute(
        tv_f,
        &[1, 0],
        &WireType::Tile(TypeTag::F32, vec![ctx.dt_l, ctx.td_l]),
    );
    let vt_m = to_mma(w, tv_t, ctx.dov_tag, &[ctx.dt_l, ctx.td_l]);
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let z = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    (w.emit_mmaf(tdo_m, vt_m, z, &qk_ty), t_v)
}

pub(super) fn kqk_1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    k_span: (u64, u64, u64),
    tq_m: u64,
    keep_nt: bool,
    tok: u64,
) -> (u64, Option<u64>, u64) {
    let (tk_f, t_k) = load_t1d(w, ctx, ctx.k_buf, ctx.k_dt, k_span, tok);
    let tk_nt = if keep_nt {
        Some(to_mma(w, tk_f, ctx.qk_tag, &[ctx.td_l, ctx.dt_l]))
    } else {
        None
    };
    let tk_t = w.emit_permute(
        tk_f,
        &[1, 0],
        &WireType::Tile(TypeTag::F32, vec![ctx.dt_l, ctx.td_l]),
    );
    let kt_m = to_mma(w, tk_t, ctx.qk_tag, &[ctx.dt_l, ctx.td_l]);
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let z = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let qk = w.emit_mmaf(tq_m, kt_m, z, &qk_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, ctx.td_l]);
    let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &qk_ty);
    (s_ij, tk_nt, t_k)
}

fn axis_bounds(w: &mut BodyWriter<'_>, start: u64, lim: u64, shape: [i64; 2]) -> (u64, u64) {
    let len = shape[0].max(shape[1]);
    let i32_ty = WireType::Tile(TypeTag::I32, shape.into());
    let iota = w.emit_iota(len);
    let idx_r = w.emit_reshape(iota, &i32_ty);
    let s_t = w.bcast_scalar(start, TypeTag::I32, &shape);
    let vals = w.emit_addi(s_t, idx_r, &i32_ty);
    let l_t = w.bcast_scalar(lim, TypeTag::I32, &shape);
    let ok = w.emit_cmpi(wire::PRED_LT, vals, l_t, &shape);
    (vals, ok)
}

pub(super) fn pull_mask(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    q_rng: (u64, u64),
    k_rng: (u64, u64),
    qb_opt: Option<u64>,
) -> u64 {
    let i32_r = WireType::Tile(TypeTag::I32, vec![ctx.td_l, 1]);
    let i32_qk = WireType::Tile(TypeTag::I32, vec![ctx.td_l, ctx.td_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![ctx.td_l, ctx.td_l]);
    let (qrows, mut qok) = axis_bounds(w, q_rng.0, q_rng.1, [ctx.td_l, 1]);
    if let Some(qb) = qb_opt {
        let bs_r = w.bcast_scalar(ctx.bs_v, TypeTag::I32, &[ctx.td_l, 1]);
        let qblk = w.emit_divi(qrows, bs_r, wire::ROUND_ZERO, &i32_r);
        let qb_r = w.bcast_scalar(qb, TypeTag::I32, &[ctx.td_l, 1]);
        let eq = w.emit_cmpi(wire::PRED_EQ, qblk, qb_r, &[ctx.td_l, 1]);
        qok = w.emit_andi(qok, eq, &WireType::Tile(TypeTag::I1, vec![ctx.td_l, 1]));
    }
    let (kcols, kok) = axis_bounds(w, k_rng.0, k_rng.1, [1, ctx.td_l]);
    let qok_2d = w.emit_bcast(qok, &i1_qk);
    let kok_2d = w.emit_bcast(kok, &i1_qk);
    let mut mask = w.emit_andi(qok_2d, kok_2d, &i1_qk);
    if ctx.mask.masked() {
        let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
        let sh = w.emit_subi(ctx.sk_v, ctx.sq_v, &i32_0d);
        let sh_r = w.bcast_scalar(sh, TypeTag::I32, &[ctx.td_l, 1]);
        let lim = w.emit_addi(qrows, sh_r, &i32_r);
        let vis = if ctx.mask == super::super::uop::AttnMask::Canvas {
            canvas_1d(w, (kcols, lim), ctx.c0_v, [ctx.td_l, ctx.td_l], false)
        } else {
            let kcols_2d = w.emit_bcast(kcols, &i32_qk);
            let lim_2d = w.emit_bcast(lim, &i32_qk);
            w.emit_cmpi(wire::PRED_LE, kcols_2d, lim_2d, &[ctx.td_l, ctx.td_l])
        };
        mask = w.emit_andi(mask, vis, &i1_qk);
    }
    mask
}

fn canvas_1d(
    w: &mut BodyWriter<'_>,
    kl: (u64, u64),
    c0_s: u64,
    shape: [i64; 2],
    trans: bool,
) -> u64 {
    let [rn, cn] = shape;
    let l_sh = if trans { [1, cn] } else { [rn, 1] };
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_l = WireType::Tile(TypeTag::I32, l_sh.into());
    let i32_2d = WireType::Tile(TypeTag::I32, vec![rn, cn]);
    let i1_2d = WireType::Tile(TypeTag::I1, vec![rn, cn]);
    let one = w.const_i32(1);
    let c0_m1 = w.emit_subi(c0_s, one, &i32_0d);
    let c0_l = w.bcast_scalar(c0_m1, TypeTag::I32, &l_sh);
    let eff_1d = w.emit_mini(kl.1, c0_l, &i32_l);
    let k_2d = w.emit_bcast(kl.0, &i32_2d);
    let eff_2d = w.emit_bcast(eff_1d, &i32_2d);
    let le_eff = w.emit_cmpi(wire::PRED_LE, k_2d, eff_2d, &shape);
    let lim_2d = w.emit_bcast(kl.1, &i32_2d);
    let eq_diag = w.emit_cmpi(wire::PRED_EQ, k_2d, lim_2d, &shape);
    w.emit_select(le_eff, le_eff, eq_diag, &i1_2d)
}

pub(super) fn canvas_vis(
    w: &mut BodyWriter<'_>,
    k_2d: u64,
    lim_2d: u64,
    c0_2d: u64,
    shape: [i64; 2],
) -> u64 {
    let i1_2d = WireType::Tile(TypeTag::I1, vec![shape[0], shape[1]]);
    let causal_ok = w.emit_cmpi(wire::PRED_LE, k_2d, lim_2d, &shape);
    let lt_c0 = w.emit_cmpi(wire::PRED_LT, k_2d, c0_2d, &shape);
    let eq_diag = w.emit_cmpi(wire::PRED_EQ, k_2d, lim_2d, &shape);
    let all_true = w.emit_cmpi(wire::PRED_LE, k_2d, k_2d, &shape);
    let canvas_ok = w.emit_select(lt_c0, all_true, eq_diag, &i1_2d);
    let committed = w.emit_cmpi(wire::PRED_LT, lim_2d, c0_2d, &shape);
    w.emit_select(committed, causal_ok, canvas_ok, &i1_2d)
}

fn rect_causal(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    shape: [i64; 2],
    idxs: (u64, u64),
    trans: bool,
) -> u64 {
    let [rn, cn] = shape;
    let (r_idx, c_idx) = idxs;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_2d = WireType::Tile(TypeTag::I32, vec![rn, cn]);
    let sh = w.emit_subi(ctx.sk_v, ctx.sq_v, &i32_0d);
    let (k_1d, lim_1d) = if trans {
        let i32_c = WireType::Tile(TypeTag::I32, vec![1, cn]);
        let sh_c = w.bcast_scalar(sh, TypeTag::I32, &[1, cn]);
        let lim = w.emit_addi(c_idx, sh_c, &i32_c);
        (r_idx, lim)
    } else {
        let i32_r = WireType::Tile(TypeTag::I32, vec![rn, 1]);
        let sh_r = w.bcast_scalar(sh, TypeTag::I32, &[rn, 1]);
        let lim = w.emit_addi(r_idx, sh_r, &i32_r);
        (c_idx, lim)
    };
    if ctx.mask == super::super::uop::AttnMask::Canvas {
        canvas_1d(w, (k_1d, lim_1d), ctx.c0_v, shape, trans)
    } else {
        let k_2d = w.emit_bcast(k_1d, &i32_2d);
        let lim_2d = w.emit_bcast(lim_1d, &i32_2d);
        w.emit_cmpi(wire::PRED_LE, k_2d, lim_2d, &shape)
    }
}

pub(super) fn rect_mask(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    q: (u64, u64, i64),
    k: (u64, u64, i64),
    trans: bool,
) -> u64 {
    let (rn, cn) = if trans { (k.2, q.2) } else { (q.2, k.2) };
    let (r0, r_lim, c0, c_lim) = if trans {
        (k.0, k.1, q.0, q.1)
    } else {
        (q.0, q.1, k.0, k.1)
    };
    let i1_2d = WireType::Tile(TypeTag::I1, vec![rn, cn]);
    let (r_idx, r_ok) = axis_bounds(w, r0, r_lim, [rn, 1]);
    let (c_idx, c_ok) = axis_bounds(w, c0, c_lim, [1, cn]);
    let rok_2d = w.emit_bcast(r_ok, &i1_2d);
    let cok_2d = w.emit_bcast(c_ok, &i1_2d);
    let mut mask = w.emit_andi(rok_2d, cok_2d, &i1_2d);
    if ctx.mask.masked() {
        let c_le = rect_causal(w, ctx, [rn, cn], (r_idx, c_idx), trans);
        mask = w.emit_andi(mask, c_le, &i1_2d);
    }
    mask
}

fn sm_rowstat(
    w: &mut BodyWriter<'_>,
    td_l: i64,
    s_m: u64,
    m_prev: u64,
    m_csts: (u64, u64),
) -> [u64; 4] {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![td_l, td_l]);
    let m_ty = WireType::Tile(TypeTag::F32, vec![td_l, 1]);
    let rmax_1d = w.emit_reduce(s_m, 1, &[td_l], ReduceOp::Max, DType::F32);
    let rmax = w.emit_reshape(rmax_1d, &m_ty);
    let m_ij = w.emit_binf(Opcode::MaxF, m_prev, rmax, &m_ty);
    let m_gt = w.emit_cmpf(wire::PRED_GT, m_ij, m_csts.0, &[td_l, 1]);
    let m_safe = w.emit_select(m_gt, m_ij, m_csts.1, &m_ty);
    let ms_qk = w.emit_bcast(m_safe, &qk_ty);
    let s_sub = w.emit_binf(Opcode::SubF, s_m, ms_qk, &qk_ty);
    let p = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
    let p_sum = w.emit_reduce(p, 1, &[td_l], ReduceOp::Sum, DType::F32);
    let ts = w.emit_reshape(p_sum, &m_ty);
    let m_diff = w.emit_binf(Opcode::SubF, m_prev, m_safe, &m_ty);
    let alpha = w.emit_unaryf(Opcode::Exp2, m_diff, &m_ty);
    [m_ij, p, ts, alpha]
}

pub(super) fn pull_smstep(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    q_info: (u64, u64, u64, u64, Option<u64>),
    k_info: (u64, u64, u64),
    m_csts: (u64, u64),
    nit: &[u64],
) -> Vec<u64> {
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let m_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    let (s_ij, _, t_k) = kqk_1d(w, ctx, k_info, q_info.2, false, nit[3]);
    let mask = pull_mask(w, ctx, (q_info.0, q_info.1), (k_info.0, k_info.1), q_info.4);
    let neg_inf_qk = w.splat_f32(f32::NEG_INFINITY, &[ctx.td_l, ctx.td_l]);
    let s_m = w.emit_select(mask, s_ij, neg_inf_qk, &qk_ty);
    let [m_ij, p, ts, alpha] = sm_rowstat(w, ctx.td_l, s_m, nit[0], m_csts);
    let l_next = w.emit_fma(nit[1], alpha, ts, &m_ty);
    let (dp_ij, t_v) = vdp_1d(w, ctx, k_info, q_info.3, t_k);
    let p_dp = w.emit_binf(Opcode::MulF, p, dp_ij, &qk_ty);
    let td_1d = w.emit_reduce(p_dp, 1, &[ctx.td_l], ReduceOp::Sum, DType::F32);
    let td_sum = w.emit_reshape(td_1d, &m_ty);
    let d_next = w.emit_fma(nit[2], alpha, td_sum, &m_ty);
    vec![m_ij, l_next, d_next, t_v]
}
