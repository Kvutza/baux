//! Binary Tile IR emitter for `Pattern::FlashAttn`.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::LOG2_E;

use super::super::uop::{AttnMask, DType, KernelSpec, Pattern};
use super::arith::{dim_val, param_val};
use super::attn_op::{AttnOut, AttnStep, finish_attn, load_kmma, load_qmma, softmax_pv};
use super::grid::attn_tile;
use super::pool::WireType;
use super::pull_mask::canvas_vis;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct FlashCtx {
    bm_i: i32,
    bm_l: i64,
    bn_l: i64,
    dt_l: i64,
    k_dt: DType,
    qk_tag: TypeTag,
    pv_k: u64,
    tq_mma: u64,
    head: u64,
    c0: u64,
    lat: u32,
    tok1: u64,
    qk_scale: u64,
    iota_n: u64,
    sk_2d: u64,
    causal_lim: Option<u64>,
    canvas_c0: Option<u64>,
    neg_inf_qk: u64,
    zero_qk: u64,
    bn_v: u64,
    step: AttnStep,
}

fn attn_views(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    bufs: [usize; 4],
    dims: [u64; 4],
    tiles: [i32; 3],
) -> [u64; 4] {
    let [q_buf, k_buf, v_buf, out_buf] = bufs;
    let [h_v, sq_v, sk_v, d_v] = dims;
    let [bm_i, bn_i, dt_i] = tiles;
    let (q_tag, k_tag, v_tag, o_tag) = (
        wire::dtype_tag(spec.bufs[q_buf].dtype),
        wire::dtype_tag(spec.bufs[k_buf].dtype),
        wire::dtype_tag(spec.bufs[v_buf].dtype),
        wire::dtype_tag(spec.bufs[out_buf].dtype),
    );
    let pad = Some(wire::PAD_ZERO);
    let tv_q = w.view_3d(q_buf as u64, q_tag, h_v, sq_v, d_v);
    let pv_q = w.part_view(
        tv_q,
        &[1, bm_i, dt_i],
        q_tag,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    );
    let tv_k = w.view_3d(k_buf as u64, k_tag, h_v, sk_v, d_v);
    let pv_k = w.part_view(
        tv_k,
        &[1, bn_i, dt_i],
        k_tag,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    );
    let tv_v = w.view_3d(v_buf as u64, v_tag, h_v, sk_v, d_v);
    let pv_v = w.part_view(
        tv_v,
        &[1, bn_i, dt_i],
        v_tag,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    );
    let tv_o = w.view_3d(out_buf as u64, o_tag, h_v, sq_v, d_v);
    let pv_o = w.part_view(
        tv_o,
        &[1, bm_i, dt_i],
        o_tag,
        &wire::DTHREE,
        &wire::STHREE,
        None,
    );
    [pv_q, pv_k, pv_v, pv_o]
}

fn causal_jlim(
    w: &mut BodyWriter<'_>,
    causal: bool,
    bm_i: i32,
    offs_m_base: u64,
    seqs: (u64, u64),
    c01: (u64, u64),
) -> u64 {
    let (sq_v, sk_v) = seqs;
    if !causal {
        return sk_v;
    }
    let (c0, c1) = c01;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let bm_m1 = w.const_i32(bm_i - 1);
    let q_top = w.emit_addi(offs_m_base, bm_m1, &i32_0d);
    let sq_m1 = w.emit_subi(sq_v, c1, &i32_0d);
    let sq_pos = w.emit_cmpi(wire::PRED_GT, sq_m1, c0, &[]);
    let sq_cl = w.emit_select(sq_pos, sq_m1, c0, &i32_0d);
    let q_max = w.emit_mini(q_top, sq_cl, &i32_0d);
    let dk_sq = w.emit_subi(sk_v, sq_v, &i32_0d);
    let qp1 = w.emit_addi(q_max, c1, &i32_0d);
    let lim = w.emit_addi(dk_sq, qp1, &i32_0d);
    let lim_gt0 = w.emit_cmpi(wire::PRED_GT, lim, c0, &[]);
    let lim_nn = w.emit_select(lim_gt0, lim, c0, &i32_0d);
    w.emit_mini(sk_v, lim_nn, &i32_0d)
}

fn attn_coords(
    w: &mut BodyWriter<'_>,
    bm: (i32, i64),
    bn_l: i64,
    q_tile: u64,
    seqs: (u64, u64),
    causal: bool,
) -> (u64, u64, u64, Option<u64>) {
    let (bm_i, bm_l) = bm;
    let (sq_v, sk_v) = seqs;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_qk = WireType::Tile(TypeTag::I32, vec![bm_l, bn_l]);
    let bm_c = w.const_i32(bm_i);
    let offs_m_base = w.emit_muli(q_tile, bm_c, &i32_0d);
    let offs_m_bcast = w.bcast_scalar(offs_m_base, TypeTag::I32, &[bm_l]);
    let iota_m = w.emit_iota(bm_l);
    let offs_m_1d = w.emit_addi(
        offs_m_bcast,
        iota_m,
        &WireType::Tile(TypeTag::I32, vec![bm_l]),
    );
    let offs_m_col = w.emit_reshape(offs_m_1d, &WireType::Tile(TypeTag::I32, vec![bm_l, 1]));
    let offs_m = w.emit_bcast(offs_m_col, &i32_qk);
    let iota_n_1d = w.emit_iota(bn_l);
    let iota_n_row = w.emit_reshape(iota_n_1d, &WireType::Tile(TypeTag::I32, vec![1, bn_l]));
    let iota_n = w.emit_bcast(iota_n_row, &i32_qk);
    let sk_2d = w.bcast_scalar(sk_v, TypeTag::I32, &[bm_l, bn_l]);
    let causal_lim = if causal {
        let shift = w.emit_subi(sk_v, sq_v, &i32_0d);
        let shift_2d = w.bcast_scalar(shift, TypeTag::I32, &[bm_l, bn_l]);
        Some(w.emit_addi(offs_m, shift_2d, &i32_qk))
    } else {
        None
    };
    (offs_m_base, iota_n, sk_2d, causal_lim)
}

fn flash_step(w: &mut BodyWriter<'_>, fc: &FlashCtx, j: u64, iter: &[u64]) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let qk_ty = WireType::Tile(TypeTag::F32, vec![fc.bm_l, fc.bn_l]);
    let i32_qk = WireType::Tile(TypeTag::I32, vec![fc.bm_l, fc.bn_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![fc.bm_l, fc.bn_l]);

    let tk_mma = load_kmma(
        w,
        fc.pv_k,
        [fc.head, j, fc.c0],
        (fc.k_dt, fc.qk_tag, fc.bn_l, fc.dt_l, fc.lat),
        fc.tok1,
    );
    let qk = w.emit_mmaf(fc.tq_mma, tk_mma, fc.zero_qk, &qk_ty);
    let qk_scaled = w.emit_binf(Opcode::MulF, qk, fc.qk_scale, &qk_ty);

    let n_base = w.emit_muli(j, fc.bn_v, &i32_0d);
    let n_bcast = w.bcast_scalar(n_base, TypeTag::I32, &[fc.bm_l, fc.bn_l]);
    let offs_n = w.emit_addi(n_bcast, fc.iota_n, &i32_qk);
    let mut mask = w.emit_cmpi(wire::PRED_LT, offs_n, fc.sk_2d, &[fc.bm_l, fc.bn_l]);
    if let Some(lim) = fc.causal_lim {
        let vis = if let Some(c0t) = fc.canvas_c0 {
            canvas_vis(w, offs_n, lim, c0t, [fc.bm_l, fc.bn_l])
        } else {
            w.emit_cmpi(wire::PRED_LE, offs_n, lim, &[fc.bm_l, fc.bn_l])
        };
        mask = w.emit_andi(mask, vis, &i1_qk);
    }
    let qk_masked = w.emit_select(mask, qk_scaled, fc.neg_inf_qk, &qk_ty);
    let out = softmax_pv(
        w,
        &fc.step,
        qk_masked,
        [iter[0], iter[1], iter[2]],
        [fc.head, j, fc.c0],
        fc.tok1,
    );
    vec![out[0], out[1], out[2]]
}

fn flash_scale(w: &mut BodyWriter<'_>, spec: &KernelSpec, d_v: u64, shape: [i64; 2]) -> u64 {
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());
    let scale_s = if !spec.scalars.is_empty() {
        param_val(w, spec, 0)
    } else {
        let df = w.emit_itof(d_v, false, &f32_0d);
        w.emit_unaryf(Opcode::Rsqrt, df, &f32_0d)
    };
    let log2e = w.const_f32(LOG2_E);
    let qk_scale_s = w.emit_binf(Opcode::MulF, scale_s, log2e, &f32_0d);
    w.bcast_scalar(qk_scale_s, TypeTag::F32, &shape)
}

fn flash_consts(
    w: &mut BodyWriter<'_>,
    tiles: [i64; 3],
    bn_i: i32,
    causal: bool,
    offs_m_base: u64,
    seqs: (u64, u64),
    c01: (u64, u64),
) -> [u64; 7] {
    let [bm_l, bn_l, dt_l] = tiles;
    let neg_inf_qk = w.splat_f32(f32::NEG_INFINITY, &[bm_l, bn_l]);
    let neg_inf_m = w.splat_f32(f32::NEG_INFINITY, &[bm_l, 1]);
    let zero_m = w.splat_f32(0.0, &[bm_l, 1]);
    let zero_qk = w.zero_tile(DType::F32, &[bm_l, bn_l]);
    let acc0 = w.zero_tile(DType::F32, &[bm_l, dt_l]);
    let bn_v = w.const_i32(bn_i);
    let j_lim_s = causal_jlim(w, causal, bm_l as i32, offs_m_base, seqs, c01);
    let num_kv = w.emit_divi(
        j_lim_s,
        bn_v,
        wire::ROUND_POSINF,
        &WireType::Tile(TypeTag::I32, Vec::new()),
    );
    [neg_inf_qk, neg_inf_m, zero_m, zero_qk, acc0, bn_v, num_kv]
}

fn canvas_tile(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    mask: AttnMask,
    canvas0: super::super::uop::Dim,
    shape: [i64; 2],
) -> Option<u64> {
    if mask != AttnMask::Canvas {
        return None;
    }
    let c0v = dim_val(w, spec, canvas0);
    Some(w.bcast_scalar(c0v, TypeTag::I32, &shape))
}

fn build_flash(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    dims: [u64; 4],
    pid: (u64, u64),
    tok0: u64,
) -> (FlashCtx, u64, u64, u64, u64) {
    let Pattern::FlashAttn {
        mask,
        canvas0,
        q_buf,
        k_buf,
        v_buf,
        out_buf,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected FlashAttn");
    };
    let (bm, bn, dtile) = attn_tile(spec.schedule);
    let (bm_l, bn_l, dt_l) = (bm as i64, bn as i64, dtile as i64);
    let (c0, c1) = (w.const_i32(0), w.const_i32(1));
    let lat = spec.schedule.load_latency.max(2);
    let qk_tag = wire::mma_pair(spec.bufs[*q_buf].dtype, spec.bufs[*k_buf].dtype);
    let pv_tag = wire::mma_pair(spec.bufs[*v_buf].dtype, spec.bufs[*v_buf].dtype);
    let pvs = attn_views(
        w,
        spec,
        [*q_buf, *k_buf, *v_buf, *out_buf],
        dims,
        [bm as i32, bn as i32, dtile as i32],
    );
    let (tq_mma, tok1) = load_qmma(
        w,
        pvs[0],
        [pid.1, pid.0, c0],
        (spec.bufs[*q_buf].dtype, qk_tag, bm_l, dt_l, lat),
        tok0,
    );
    let qk_scale = flash_scale(w, spec, dims[3], [bm_l, bn_l]);
    let coords = attn_coords(
        w,
        (bm as i32, bm_l),
        bn_l,
        pid.0,
        (dims[1], dims[2]),
        mask.masked(),
    );
    let cst = flash_consts(
        w,
        [bm_l, bn_l, dt_l],
        bn as i32,
        mask.masked(),
        coords.0,
        (dims[1], dims[2]),
        (c0, c1),
    );
    let fc = FlashCtx {
        bm_i: bm as i32,
        bm_l,
        bn_l,
        dt_l,
        k_dt: spec.bufs[*k_buf].dtype,
        qk_tag,
        pv_k: pvs[1],
        tq_mma,
        head: pid.1,
        c0,
        lat,
        tok1,
        qk_scale,
        iota_n: coords.1,
        sk_2d: coords.2,
        causal_lim: coords.3,
        canvas_c0: canvas_tile(w, spec, *mask, *canvas0, [bm_l, bn_l]),
        neg_inf_qk: cst[0],
        zero_qk: cst[3],
        bn_v: cst[5],
        step: AttnStep {
            bm_l,
            bn_l,
            dt_l,
            v_dt: spec.bufs[*v_buf].dtype,
            pv_tag,
            pv_v: pvs[2],
            lat,
            neg_inf_m: cst[1],
            zero_m: cst[2],
        },
    };
    (fc, c1, cst[6], cst[4], pvs[3])
}

pub(super) fn emit_attn(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    pid_y: u64,
    tok0: u64,
) {
    let Pattern::FlashAttn {
        seq_q,
        seq_kv,
        heads,
        head_dim,
        out_buf,
        ..
    } = &spec.pattern
    else {
        return;
    };
    let sq_v = dim_val(w, spec, *seq_q);
    let sk_v = dim_val(w, spec, *seq_kv);
    let h_v = dim_val(w, spec, *heads);
    let d_v = dim_val(w, spec, *head_dim);
    let (fc, c1, num_kv, acc0, pv_o) =
        build_flash(w, spec, [h_v, sq_v, sk_v, d_v], (pid_x, pid_y), tok0);
    let m_ty = WireType::Tile(TypeTag::F32, vec![fc.bm_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![fc.bm_l, fc.dt_l]);
    let loop_out = w.emit_for(
        fc.c0,
        num_kv,
        c1,
        &[
            (fc.step.neg_inf_m, m_ty.clone()),
            (fc.step.zero_m, m_ty),
            (acc0, acc_ty),
        ],
        |w, j, iter| flash_step(w, &fc, j, iter),
    );
    let ao = AttnOut {
        bm_i: fc.bm_i,
        bm_l: fc.bm_l,
        dt_l: fc.dt_l,
        o_dt: spec.bufs[*out_buf].dtype,
        pv_o,
        zero_m: fc.step.zero_m,
        h_dim: h_v,
        sq_v,
        head: pid_y,
        q_tile: pid_x,
        c0: fc.c0,
        lse_buf: (spec.bufs.len() > 4).then_some(4),
    };
    finish_attn(w, &ao, [loop_out[0], loop_out[1], loop_out[2]], fc.tok1);
}
