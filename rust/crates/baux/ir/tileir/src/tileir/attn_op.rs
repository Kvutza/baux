//! Shared forward-attention MMA tile loads, online softmax step, and LSE store.

use alloc::vec;
use core::f32::consts::LOG2_E;

use super::super::uop::{DType, ReduceOp};
use super::arith::to_mma;
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

pub(super) struct AttnStep {
    pub(super) bm_l: i64,
    pub(super) bn_l: i64,
    pub(super) dt_l: i64,
    pub(super) v_dt: DType,
    pub(super) pv_tag: TypeTag,
    pub(super) pv_v: u64,
    pub(super) lat: u32,
    pub(super) neg_inf_m: u64,
    pub(super) zero_m: u64,
}

pub(super) struct AttnOut {
    pub(super) bm_i: i32,
    pub(super) bm_l: i64,
    pub(super) dt_l: i64,
    pub(super) o_dt: DType,
    pub(super) pv_o: u64,
    pub(super) zero_m: u64,
    pub(super) h_dim: u64,
    pub(super) sq_v: u64,
    pub(super) head: u64,
    pub(super) q_tile: u64,
    pub(super) c0: u64,
    pub(super) lse_buf: Option<u64>,
}

pub(super) fn load_qmma(
    w: &mut BodyWriter<'_>,
    pv_q: u64,
    idxs: [u64; 3],
    cfg: (DType, TypeTag, i64, i64, u32),
    tok0: u64,
) -> (u64, u64) {
    let (q_dt, qk_tag, bm_l, dt_l, lat) = cfg;
    let q_tag = wire::dtype_tag(q_dt);
    let (raw_q, tok1) = w.load_view(
        pv_q,
        &idxs,
        tok0,
        &WireType::Tile(q_tag, vec![1, bm_l, dt_l]),
        true,
        lat,
    );
    let tq_r = w.emit_reshape(raw_q, &WireType::Tile(q_tag, vec![bm_l, dt_l]));
    let tq_mma = if q_tag == qk_tag {
        tq_r
    } else {
        let tq = w.cast_f32(tq_r, q_dt, &[bm_l, dt_l]);
        to_mma(w, tq, qk_tag, &[bm_l, dt_l])
    };
    (tq_mma, tok1)
}

pub(super) fn load_kmma(
    w: &mut BodyWriter<'_>,
    pv_k: u64,
    idxs: [u64; 3],
    cfg: (DType, TypeTag, i64, i64, u32),
    tok: u64,
) -> u64 {
    let (k_dt, qk_tag, bn_l, dt_l, lat) = cfg;
    let k_tag = wire::dtype_tag(k_dt);
    let (raw_k, _) = w.load_view(
        pv_k,
        &idxs,
        tok,
        &WireType::Tile(k_tag, vec![1, bn_l, dt_l]),
        true,
        lat,
    );
    let tk_r = w.emit_reshape(raw_k, &WireType::Tile(k_tag, vec![bn_l, dt_l]));
    if k_tag == qk_tag {
        w.emit_permute(tk_r, &[1, 0], &WireType::Tile(qk_tag, vec![dt_l, bn_l]))
    } else {
        let tk_f = w.cast_f32(tk_r, k_dt, &[bn_l, dt_l]);
        let tk_t = w.emit_permute(
            tk_f,
            &[1, 0],
            &WireType::Tile(TypeTag::F32, vec![dt_l, bn_l]),
        );
        to_mma(w, tk_t, qk_tag, &[dt_l, bn_l])
    }
}

fn load_vp(
    w: &mut BodyWriter<'_>,
    st: &AttnStep,
    p: u64,
    v_idxs: [u64; 3],
    v_tok: u64,
) -> (u64, u64, u64) {
    let v_tag = wire::dtype_tag(st.v_dt);
    let (raw_v, t_v) = w.load_view(
        st.pv_v,
        &v_idxs,
        v_tok,
        &WireType::Tile(v_tag, vec![1, st.bn_l, st.dt_l]),
        true,
        st.lat,
    );
    let tv_r = w.emit_reshape(raw_v, &WireType::Tile(v_tag, vec![st.bn_l, st.dt_l]));
    let p_mma = to_mma(w, p, st.pv_tag, &[st.bm_l, st.bn_l]);
    let tv_mma = if v_tag == st.pv_tag {
        tv_r
    } else {
        let tv = w.cast_f32(tv_r, st.v_dt, &[st.bn_l, st.dt_l]);
        to_mma(w, tv, st.pv_tag, &[st.bn_l, st.dt_l])
    };
    (p_mma, tv_mma, t_v)
}

pub(super) fn softmax_pv(
    w: &mut BodyWriter<'_>,
    st: &AttnStep,
    qk_masked: u64,
    state: [u64; 3],
    v_idxs: [u64; 3],
    v_tok: u64,
) -> [u64; 4] {
    let [m_i, l_i, acc_cur] = state;
    let qk_ty = WireType::Tile(TypeTag::F32, vec![st.bm_l, st.bn_l]);
    let m_ty = WireType::Tile(TypeTag::F32, vec![st.bm_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![st.bm_l, st.dt_l]);

    let rmax_1d = w.emit_reduce(qk_masked, 1, &[st.bm_l], ReduceOp::Max, DType::F32);
    let row_max = w.emit_reshape(rmax_1d, &m_ty);
    let m_ij = w.emit_binf(Opcode::MaxF, m_i, row_max, &m_ty);

    // Guard `-inf - (-inf) = NaN` when an entire query row is masked out.
    let m_valid = w.emit_cmpf(wire::PRED_GT, m_ij, st.neg_inf_m, &[st.bm_l, 1]);
    let m_safe = w.emit_select(m_valid, m_ij, st.zero_m, &m_ty);

    let m_qk = w.emit_bcast(m_safe, &qk_ty);
    let qk_shift = w.emit_binf(Opcode::SubF, qk_masked, m_qk, &qk_ty);
    let p = w.emit_unaryf(Opcode::Exp2, qk_shift, &qk_ty);

    let l_1d = w.emit_reduce(p, 1, &[st.bm_l], ReduceOp::Sum, DType::F32);
    let l_ij = w.emit_reshape(l_1d, &m_ty);
    let m_diff = w.emit_binf(Opcode::SubF, m_i, m_safe, &m_ty);
    let alpha = w.emit_unaryf(Opcode::Exp2, m_diff, &m_ty);
    let l_next = w.emit_fma(l_i, alpha, l_ij, &m_ty);

    let alpha_acc = w.emit_bcast(alpha, &acc_ty);
    let acc_s = w.emit_binf(Opcode::MulF, acc_cur, alpha_acc, &acc_ty);

    let (p_mma, tv_mma, t_v) = load_vp(w, st, p, v_idxs, v_tok);
    let acc_next = w.emit_mmaf(p_mma, tv_mma, acc_s, &acc_ty);
    [m_ij, l_next, acc_next, t_v]
}

pub(super) fn finish_attn(
    w: &mut BodyWriter<'_>,
    ao: &AttnOut,
    final_vals: [u64; 3],
    tok_final: u64,
) {
    let [m_final, l_final, acc_final] = final_vals;
    let m_ty = WireType::Tile(TypeTag::F32, vec![ao.bm_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![ao.bm_l, ao.dt_l]);
    let o_tag = wire::dtype_tag(ao.o_dt);

    let one_m = w.splat_f32(1.0, &[ao.bm_l, 1]);
    let l_pos = w.emit_cmpf(wire::PRED_GT, l_final, ao.zero_m, &[ao.bm_l, 1]);
    let l_safe = w.emit_select(l_pos, l_final, one_m, &m_ty);
    let inv_raw = w.emit_binf(Opcode::DivF, one_m, l_safe, &m_ty);
    let inv_l = w.emit_select(l_pos, inv_raw, ao.zero_m, &m_ty);
    let inv_acc = w.emit_bcast(inv_l, &acc_ty);
    let out_f32 = w.emit_binf(Opcode::MulF, acc_final, inv_acc, &acc_ty);

    let out_c = w.cast_from(out_f32, ao.o_dt, &[ao.bm_l, ao.dt_l]);
    let out_3d = w.emit_reshape(out_c, &WireType::Tile(o_tag, vec![1, ao.bm_l, ao.dt_l]));
    let tok_o = w.store_view(out_3d, ao.pv_o, &[ao.head, ao.q_tile, ao.c0], tok_final);
    if let Some(lse_buf) = ao.lse_buf {
        let log2e_m = w.splat_f32(LOG2_E, &[ao.bm_l, 1]);
        let ln_l = w.emit_unaryf(Opcode::Log, l_safe, &m_ty);
        let log2_l = w.emit_binf(Opcode::MulF, ln_l, log2e_m, &m_ty);
        let lse_raw = w.emit_binf(Opcode::AddF, m_final, log2_l, &m_ty);
        let big_m = w.splat_f32(1.0e30, &[ao.bm_l, 1]);
        let lse_safe = w.emit_select(l_pos, lse_raw, big_m, &m_ty);
        let tv_l = w.view_2d(lse_buf, TypeTag::F32, ao.h_dim, ao.sq_v);
        let pv_l = w.part_view(
            tv_l,
            &[1, ao.bm_i],
            TypeTag::F32,
            &wire::DTWO,
            &wire::STWO,
            None,
        );
        let lse_2d = w.emit_reshape(lse_safe, &WireType::Tile(TypeTag::F32, vec![1, ao.bm_l]));
        let _ = w.store_view(lse_2d, pv_l, &[ao.head, ao.q_tile], tok_o);
    }
}
