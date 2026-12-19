//! Binary Tile IR emitter for `Pattern::BlockSparseAttn`.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::LOG2_E;

use super::super::uop::{AttnMask, DType, Dim, KernelSpec, Pattern};
use super::arith::{attn_scale, dim_val};
use super::attn_op::{AttnOut, AttnStep, finish_attn, load_kmma, load_qmma, softmax_pv};
use super::grid::sparse_outer;
use super::mem::{iota_2d, read_i32};
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct SparseCtx {
    td_i: i32,
    td_l: i64,
    dt_l: i64,
    k_dt: DType,
    qk_tag: TypeTag,
    sel_buf: usize,
    cnt_buf: usize,
    pv_k: u64,
    tq_mma: u64,
    kvh: u64,
    c0: u64,
    c1: u64,
    sk_v: u64,
    bs_v: u64,
    selk_v: u64,
    td_s: u64,
    lat: u32,
    qk_scale: u64,
    neg_inf_qk: u64,
    zero_qk: u64,
    offs_n_rel: u64,
    q_blk_qk: u64,
    qok_qk: u64,
    causal_lim: Option<u64>,
    canvas_c0: Option<u64>,
    step: AttnStep,
}

fn sparse_sub(
    w: &mut BodyWriter<'_>,
    sc: &SparseCtx,
    bounds: (u64, u64, u64),
    sub: u64,
    nit: &[u64],
) -> Vec<u64> {
    let (b_start, b_end, row_qb) = bounds;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let qk_ty = WireType::Tile(TypeTag::F32, vec![sc.td_l, sc.td_l]);
    let i32_qk = WireType::Tile(TypeTag::I32, vec![sc.td_l, sc.td_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![sc.td_l, sc.td_l]);

    let sub_off = w.emit_muli(sub, sc.td_s, &i32_0d);
    let j0 = w.emit_addi(b_start, sub_off, &i32_0d);
    let tile_j = w.emit_divi(j0, sc.td_s, wire::ROUND_ZERO, &i32_0d);
    let tk_mma = load_kmma(
        w,
        sc.pv_k,
        [sc.kvh, tile_j, sc.c0],
        (sc.k_dt, sc.qk_tag, sc.td_l, sc.dt_l, sc.lat),
        nit[3],
    );
    let qk = w.emit_mmaf(sc.tq_mma, tk_mma, sc.zero_qk, &qk_ty);
    let qk_s = w.emit_binf(Opcode::MulF, qk, sc.qk_scale, &qk_ty);

    let jbase = w.emit_muli(tile_j, sc.td_s, &i32_0d);
    let j0_qk = w.bcast_scalar(jbase, TypeTag::I32, &[sc.td_l, sc.td_l]);
    let offs_n = w.emit_addi(j0_qk, sc.offs_n_rel, &i32_qk);
    let bend_qk = w.bcast_scalar(b_end, TypeTag::I32, &[sc.td_l, sc.td_l]);
    let on_ok = w.emit_cmpi(wire::PRED_LT, offs_n, bend_qk, &[sc.td_l, sc.td_l]);
    let bstart_qk = w.bcast_scalar(b_start, TypeTag::I32, &[sc.td_l, sc.td_l]);
    let start_ok = w.emit_cmpi(wire::PRED_GE, offs_n, bstart_qk, &[sc.td_l, sc.td_l]);
    let mut mask = w.emit_andi(row_qb, on_ok, &i1_qk);
    mask = w.emit_andi(mask, start_ok, &i1_qk);
    if let Some(lim) = sc.causal_lim {
        let vis = if let Some(c0t) = sc.canvas_c0 {
            super::pull_mask::canvas_vis(w, offs_n, lim, c0t, [sc.td_l, sc.td_l])
        } else {
            w.emit_cmpi(wire::PRED_LE, offs_n, lim, &[sc.td_l, sc.td_l])
        };
        mask = w.emit_andi(mask, vis, &i1_qk);
    }
    let qk_masked = w.emit_select(mask, qk_s, sc.neg_inf_qk, &qk_ty);
    let out = softmax_pv(
        w,
        &sc.step,
        qk_masked,
        [nit[0], nit[1], nit[2]],
        [sc.kvh, tile_j, sc.c0],
        nit[3],
    );
    out.to_vec()
}

fn sparse_sel(
    w: &mut BodyWriter<'_>,
    sc: &SparseCtx,
    qb_off: u64,
    row_qb: u64,
    sb: u64,
    sit: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let m_ty = WireType::Tile(TypeTag::F32, vec![sc.td_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![sc.td_l, sc.dt_l]);
    let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
    let (blk, t_s) = read_i32(w, sc.sel_buf as u64, s_pos, sit[3]);
    let b_start = w.emit_muli(blk, sc.bs_v, &i32_0d);
    let b_end_cand = w.emit_addi(b_start, sc.bs_v, &i32_0d);
    let b_end = w.emit_mini(b_end_cand, sc.sk_v, &i32_0d);
    let b_span = w.emit_subi(b_end, b_start, &i32_0d);
    let b_pos = w.emit_cmpi(wire::PRED_GT, b_span, sc.c0, &[]);
    let b_nn = w.emit_select(b_pos, b_span, sc.c0, &i32_0d);
    let n_sub = w.emit_divi(b_nn, sc.td_s, wire::ROUND_POSINF, &i32_0d);
    w.emit_for(
        sc.c0,
        n_sub,
        sc.c1,
        &[
            (sit[0], m_ty.clone()),
            (sit[1], m_ty),
            (sit[2], acc_ty),
            (t_s, WireType::Token),
        ],
        |w, sub, nit| sparse_sub(w, sc, (b_start, b_end, row_qb), sub, nit),
    )
}

fn sparse_qb(w: &mut BodyWriter<'_>, sc: &SparseCtx, qb: u64, oit: &[u64]) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let m_ty = WireType::Tile(TypeTag::F32, vec![sc.td_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![sc.td_l, sc.dt_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![sc.td_l, sc.td_l]);
    let (cnt_raw, t_c) = read_i32(w, sc.cnt_buf as u64, qb, oit[3]);
    let cnt_b = w.emit_mini(cnt_raw, sc.selk_v, &i32_0d);
    let qb_2d = w.bcast_scalar(qb, TypeTag::I32, &[sc.td_l, sc.td_l]);
    let eq_qb = w.emit_cmpi(wire::PRED_EQ, sc.q_blk_qk, qb_2d, &[sc.td_l, sc.td_l]);
    let row_qb = w.emit_andi(sc.qok_qk, eq_qb, &i1_qk);
    let qb_off = w.emit_muli(qb, sc.selk_v, &i32_0d);
    w.emit_for(
        sc.c0,
        cnt_b,
        sc.c1,
        &[
            (oit[0], m_ty.clone()),
            (oit[1], m_ty),
            (oit[2], acc_ty),
            (t_c, WireType::Token),
        ],
        |w, sb, sit| sparse_sel(w, sc, qb_off, row_qb, sb, sit),
    )
}

fn sparse_views(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    bufs: [usize; 4],
    dims: [u64; 5],
    tiles: [i32; 2],
) -> [u64; 4] {
    let [q_buf, k_buf, v_buf, out_buf] = bufs;
    let [h_v, kvh_v, sq_v, sk_v, d_v] = dims;
    let [td_i, dt_i] = tiles;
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
        &[1, td_i, dt_i],
        q_tag,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    );
    let tv_k = w.view_3d(k_buf as u64, k_tag, kvh_v, sk_v, d_v);
    let pv_k = w.part_view(
        tv_k,
        &[1, td_i, dt_i],
        k_tag,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    );
    let tv_v = w.view_3d(v_buf as u64, v_tag, kvh_v, sk_v, d_v);
    let pv_v = w.part_view(
        tv_v,
        &[1, td_i, dt_i],
        v_tag,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    );
    let tv_o = w.view_3d(out_buf as u64, o_tag, h_v, sq_v, d_v);
    let pv_o = w.part_view(
        tv_o,
        &[1, td_i, dt_i],
        o_tag,
        &wire::DTHREE,
        &wire::STHREE,
        None,
    );
    [pv_q, pv_k, pv_v, pv_o]
}

fn clamp_one(w: &mut BodyWriter<'_>, raw: u64, c0: u64, c1: u64) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let gt0 = w.emit_cmpi(wire::PRED_GT, raw, c0, &[]);
    w.emit_select(gt0, raw, c1, &i32_0d)
}

fn clamp_dim(w: &mut BodyWriter<'_>, spec: &KernelSpec, dim: Dim, c0: u64, c1: u64) -> u64 {
    let raw = dim_val(w, spec, dim);
    clamp_one(w, raw, c0, c1)
}

fn qb_range(
    w: &mut BodyWriter<'_>,
    pid_x: u64,
    td_i: i32,
    sq_v: u64,
    bs_v: u64,
    c01: (u64, u64),
) -> (u64, u64, u64, u64) {
    let (c0, c1) = c01;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let td_s = w.const_i32(td_i);
    let q0 = w.emit_muli(pid_x, td_s, &i32_0d);
    let sq_m1 = w.emit_subi(sq_v, c1, &i32_0d);
    let td_m1 = w.const_i32(td_i - 1);
    let q_cand = w.emit_addi(q0, td_m1, &i32_0d);
    let sq_pos = w.emit_cmpi(wire::PRED_GT, sq_m1, c0, &[]);
    let sq_clamped = w.emit_select(sq_pos, sq_m1, c0, &i32_0d);
    let q_last = w.emit_mini(q_cand, sq_clamped, &i32_0d);
    let qb_lo = w.emit_divi(q0, bs_v, wire::ROUND_ZERO, &i32_0d);
    let qb_hi = w.emit_divi(q_last, bs_v, wire::ROUND_ZERO, &i32_0d);
    let qb_hi_p1 = w.emit_addi(qb_hi, c1, &i32_0d);
    let q0_lt_sq = w.emit_cmpi(wire::PRED_LT, q0, sq_v, &[]);
    let trip = w.emit_select(q0_lt_sq, qb_hi_p1, qb_lo, &i32_0d);
    (td_s, q0, qb_lo, trip)
}

struct SparseSetup {
    sc: SparseCtx,
    qb_lo: u64,
    trip: u64,
    acc0: u64,
    tok1: u64,
    pv_o: u64,
    h_safe: u64,
    sq_v: u64,
}

struct SparseHead {
    td_i: i32,
    td_l: i64,
    dt_l: i64,
    qk_tag: TypeTag,
    pv_tag: TypeTag,
    kvh: u64,
    qk_scale_s: u64,
    pvs: [u64; 4],
    tq_mma: u64,
    tok1: u64,
    lat: u32,
}

fn sparse_head(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    dims: [u64; 8],
    pid: (u64, u64),
    c0: u64,
    tok0: u64,
) -> SparseHead {
    let Pattern::BlockSparseAttn {
        q_buf,
        k_buf,
        v_buf,
        out_buf,
        scale_param,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected BlockSparseAttn");
    };
    let td = sparse_outer(spec);
    let (td_i, td_l, dt_l) = (td as i32, td as i64, wire::ATTN_DTILE as i64);
    let qk_tag = wire::mma_pair(spec.bufs[*q_buf].dtype, spec.bufs[*k_buf].dtype);
    let pv_tag = wire::mma_pair(spec.bufs[*v_buf].dtype, spec.bufs[*v_buf].dtype);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());
    let y_kvh = w.emit_muli(pid.1, dims[1], &i32_0d);
    let kvh = w.emit_divi(y_kvh, dims[2], wire::ROUND_ZERO, &i32_0d);
    let scale_s = attn_scale(w, spec, *scale_param, dims[5]);
    let log2e_s = w.const_f32(LOG2_E);
    let qk_scale_s = w.emit_binf(Opcode::MulF, scale_s, log2e_s, &f32_0d);
    let pvs = sparse_views(
        w,
        spec,
        [*q_buf, *k_buf, *v_buf, *out_buf],
        [dims[0], dims[1], dims[3], dims[4], dims[5]],
        [td_i, wire::ATTN_DTILE as i32],
    );
    let lat = spec.schedule.load_latency.max(2);
    let (tq_mma, tok1) = load_qmma(
        w,
        pvs[0],
        [pid.1, pid.0, c0],
        (spec.bufs[*q_buf].dtype, qk_tag, td_l, dt_l, lat),
        tok0,
    );
    SparseHead {
        td_i,
        td_l,
        dt_l,
        qk_tag,
        pv_tag,
        kvh,
        qk_scale_s,
        pvs,
        tq_mma,
        tok1,
        lat,
    }
}

fn sparse_setup(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    dims: [u64; 8],
    pid: (u64, u64),
    c01: (u64, u64),
    tok0: u64,
) -> SparseSetup {
    let Pattern::BlockSparseAttn {
        mask,
        canvas0,
        k_buf,
        v_buf,
        sel_buf,
        cnt_buf,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected BlockSparseAttn");
    };
    let hd = sparse_head(w, spec, dims, pid, c01.0, tok0);
    let (td_s, q0, qb_lo, trip) = qb_range(w, pid.0, hd.td_i, dims[3], dims[6], c01);
    let neg_inf_qk = w.splat_f32(f32::NEG_INFINITY, &[hd.td_l, hd.td_l]);
    let neg_inf_m = w.splat_f32(f32::NEG_INFINITY, &[hd.td_l, 1]);
    let zero_m = w.splat_f32(0.0, &[hd.td_l, 1]);
    let zero_qk = w.zero_tile(DType::F32, &[hd.td_l, hd.td_l]);
    let acc0 = w.zero_tile(DType::F32, &[hd.td_l, hd.dt_l]);
    let qk_scale = w.bcast_scalar(hd.qk_scale_s, TypeTag::F32, &[hd.td_l, hd.td_l]);
    let qc = sparse_qcoords(w, hd.td_l, q0, (dims[3], dims[4], dims[6]), mask.masked());
    let canvas_c0 = (*mask == AttnMask::Canvas).then(|| {
        let c0v = dim_val(w, spec, *canvas0);
        w.bcast_scalar(c0v, TypeTag::I32, &[hd.td_l, hd.td_l])
    });
    SparseSetup {
        sc: SparseCtx {
            td_i: hd.td_i,
            td_l: hd.td_l,
            dt_l: hd.dt_l,
            k_dt: spec.bufs[*k_buf].dtype,
            qk_tag: hd.qk_tag,
            sel_buf: *sel_buf,
            cnt_buf: *cnt_buf,
            pv_k: hd.pvs[1],
            tq_mma: hd.tq_mma,
            kvh: hd.kvh,
            c0: c01.0,
            c1: c01.1,
            sk_v: dims[4],
            bs_v: dims[6],
            selk_v: dims[7],
            td_s,
            lat: hd.lat,
            qk_scale,
            neg_inf_qk,
            zero_qk,
            offs_n_rel: qc.0,
            q_blk_qk: qc.1,
            qok_qk: qc.2,
            causal_lim: qc.3,
            canvas_c0,
            step: AttnStep {
                bm_l: hd.td_l,
                bn_l: hd.td_l,
                dt_l: hd.dt_l,
                v_dt: spec.bufs[*v_buf].dtype,
                pv_tag: hd.pv_tag,
                pv_v: hd.pvs[2],
                lat: hd.lat,
                neg_inf_m,
                zero_m,
            },
        },
        qb_lo,
        trip,
        acc0,
        tok1: hd.tok1,
        pv_o: hd.pvs[3],
        h_safe: dims[2],
        sq_v: dims[3],
    }
}

fn sparse_qcoords(
    w: &mut BodyWriter<'_>,
    td_l: i64,
    q0: u64,
    dims: (u64, u64, u64),
    causal: bool,
) -> (u64, u64, u64, Option<u64>) {
    let (sq_v, sk_v, bs_v) = dims;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_qk = WireType::Tile(TypeTag::I32, vec![td_l, td_l]);
    let (offs_m_qk, offs_n_rel) = iota_2d(w, td_l, td_l);
    let q0_qk = w.bcast_scalar(q0, TypeTag::I32, &[td_l, td_l]);
    let qrows_qk = w.emit_addi(q0_qk, offs_m_qk, &i32_qk);
    let bs_qk = w.bcast_scalar(bs_v, TypeTag::I32, &[td_l, td_l]);
    let q_blk_qk = w.emit_divi(qrows_qk, bs_qk, wire::ROUND_ZERO, &i32_qk);
    let sq_qk = w.bcast_scalar(sq_v, TypeTag::I32, &[td_l, td_l]);
    let qok_qk = w.emit_cmpi(wire::PRED_LT, qrows_qk, sq_qk, &[td_l, td_l]);
    let causal_lim = if causal {
        let shift = w.emit_subi(sk_v, sq_v, &i32_0d);
        let shift_qk = w.bcast_scalar(shift, TypeTag::I32, &[td_l, td_l]);
        Some(w.emit_addi(qrows_qk, shift_qk, &i32_qk))
    } else {
        None
    };
    (offs_n_rel, q_blk_qk, qok_qk, causal_lim)
}

pub(super) fn emit_sparse(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    pid_y: u64,
    tok0: u64,
) {
    let Pattern::BlockSparseAttn {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        out_buf,
        ..
    } = &spec.pattern
    else {
        return;
    };
    let (c0, c1) = (w.const_i32(0), w.const_i32(1));
    let h_v = dim_val(w, spec, *heads);
    let kvh_v = clamp_dim(w, spec, *kv_heads, c0, c1);
    let h_safe = clamp_one(w, h_v, c0, c1);
    let (sq_v, sk_v, d_v) = (
        dim_val(w, spec, *seq_q),
        dim_val(w, spec, *seq_kv),
        dim_val(w, spec, *head_dim),
    );
    let bs_v = clamp_dim(w, spec, *block_size, c0, c1);
    let selk_v = dim_val(w, spec, *sel_k);
    let su = sparse_setup(
        w,
        spec,
        [h_v, kvh_v, h_safe, sq_v, sk_v, d_v, bs_v, selk_v],
        (pid_x, pid_y),
        (c0, c1),
        tok0,
    );
    let m_ty = WireType::Tile(TypeTag::F32, vec![su.sc.td_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![su.sc.td_l, su.sc.dt_l]);
    let outer = w.emit_for(
        su.qb_lo,
        su.trip,
        su.sc.c1,
        &[
            (su.sc.step.neg_inf_m, m_ty.clone()),
            (su.sc.step.zero_m, m_ty),
            (su.acc0, acc_ty),
            (su.tok1, WireType::Token),
        ],
        |w, qb, oit| sparse_qb(w, &su.sc, qb, oit),
    );
    let ao = AttnOut {
        bm_i: su.sc.td_i,
        bm_l: su.sc.td_l,
        dt_l: su.sc.dt_l,
        o_dt: spec.bufs[*out_buf].dtype,
        pv_o: su.pv_o,
        zero_m: su.sc.step.zero_m,
        h_dim: su.h_safe,
        sq_v: su.sq_v,
        head: pid_y,
        q_tile: pid_x,
        c0: su.sc.c0,
        lse_buf: (spec.bufs.len() > 6).then_some(6),
    };
    finish_attn(w, &ao, [outer[0], outer[1], outer[2]], outer[3]);
}
