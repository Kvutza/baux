//! Partition-view, MMA conversion, and range helpers for `SparseAttnPull`.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::LOG2_E;

use super::super::uop::{DType, Dim, KernelSpec, Pattern};
use super::arith::{attn_scale, dim_val, to_mma};
use super::pool::WireType;
use super::pull_ctx::PullCtx;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

fn clamp_pos1(w: &mut BodyWriter<'_>, raw: u64, c0: u64, c1: u64) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let gt0 = w.emit_cmpi(wire::PRED_GT, raw, c0, &[]);
    w.emit_select(gt0, raw, c1, &i32_0d)
}

fn clamp_dim(w: &mut BodyWriter<'_>, spec: &KernelSpec, dim: Dim, c0: u64, c1: u64) -> u64 {
    let raw = dim_val(w, spec, dim);
    clamp_pos1(w, raw, c0, c1)
}

fn pull_dims(w: &mut BodyWriter<'_>, spec: &KernelSpec, c0: u64, c1: u64) -> ([u64; 8], u64, u64) {
    let Pattern::SparseAttnPull {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        scale_param,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected SparseAttnPull");
    };
    let h_v = dim_val(w, spec, *heads);
    let kvh_v = clamp_dim(w, spec, *kv_heads, c0, c1);
    let h_safe = clamp_pos1(w, h_v, c0, c1);
    let sq_v = dim_val(w, spec, *seq_q);
    let sk_v = dim_val(w, spec, *seq_kv);
    let d_v = dim_val(w, spec, *head_dim);
    let bs_v = clamp_dim(w, spec, *block_size, c0, c1);
    let selk_v = dim_val(w, spec, *sel_k);
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());
    let scale_s = attn_scale(w, spec, *scale_param, d_v);
    let log2e_s = w.const_f32(LOG2_E);
    let qk_sc = w.emit_binf(Opcode::MulF, scale_s, log2e_s, &f32_0d);
    (
        [h_v, h_safe, kvh_v, sq_v, sk_v, d_v, bs_v, selk_v],
        scale_s,
        qk_sc,
    )
}

pub(super) fn pull_init(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    td: u32,
    dense: bool,
    has_lse: bool,
) -> PullCtx {
    let Pattern::SparseAttnPull {
        mask,
        canvas0,
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected SparseAttnPull");
    };
    let (c0, c1) = (w.const_i32(0), w.const_i32(1));
    let (d, scale_s, qk_sc) = pull_dims(w, spec, c0, c1);
    let q_dt = spec.bufs[*q_buf].dtype;
    let k_dt = spec.bufs[*k_buf].dtype;
    let v_dt = spec.bufs[*v_buf].dtype;
    let do_dt = spec.bufs[*do_buf].dtype;
    let qk_tag = wire::mma_pair(q_dt, k_dt);
    let dov_tag = wire::mma_pair(do_dt, v_dt);
    let fast_tma = (dense || has_lse) && qk_tag != TypeTag::TF32 && dov_tag != TypeTag::TF32;
    // Dense TF32 pull spills at lat=0 on sm_89 and at lat=2 on sm_90.
    let lat = if fast_tma || (dense && w.sm < 90) {
        2
    } else {
        0
    };
    PullCtx {
        mask: *mask,
        c0_v: dim_val(w, spec, *canvas0),
        q_buf: *q_buf,
        k_buf: *k_buf,
        v_buf: *v_buf,
        do_buf: *do_buf,
        sel_buf: *sel_buf,
        cnt_buf: *cnt_buf,
        q_dt,
        k_dt,
        v_dt,
        do_dt,
        qk_tag,
        dov_tag,
        h_v: d[0],
        h_safe: d[1],
        kvh_v: d[2],
        sq_v: d[3],
        sk_v: d[4],
        d_v: d[5],
        bs_v: d[6],
        selk_v: d[7],
        td_i: td as i32,
        td_s: w.const_i32(td as i32),
        td_l: td as i64,
        dt_l: wire::ATTN_DTILE as i64,
        lat,
        fast_tma,
        c0,
        c1,
        scale_s,
        qk_sc,
    }
}

pub(super) fn make_pvn(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    dims: [u64; 3],
    rn: i64,
    pad: Option<u8>,
) -> u64 {
    let tag = wire::dtype_tag(dt);
    let ptr = if ctx.fast_tma {
        w.assume_div(buf as u64, tag, 16)
    } else {
        buf as u64
    };
    let tv = w.view_3d(ptr, tag, dims[0], dims[1], dims[2]);
    w.part_view(
        tv,
        &[1, rn as i32, ctx.dt_l as i32],
        tag,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    )
}

pub(super) fn make_pv3(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    dims: [u64; 3],
    pad: Option<u8>,
) -> u64 {
    make_pvn(w, ctx, buf, dt, dims, ctx.td_l, pad)
}

pub(super) fn make_pvr(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    rows: u64,
    cols: u64,
    rn: i64,
) -> u64 {
    let ptr = if ctx.fast_tma {
        w.assume_div(buf as u64, TypeTag::F32, 16)
    } else {
        buf as u64
    };
    let tv = w.view_2d(ptr, TypeTag::F32, rows, cols);
    w.part_view(
        tv,
        &[1, rn as i32],
        TypeTag::F32,
        &wire::DTWO,
        &wire::STWO,
        Some(wire::PAD_ZERO),
    )
}

pub(super) fn read_pvn(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    pv: u64,
    dt: DType,
    idxs: [u64; 3],
    rn: i64,
    tok: u64,
) -> (u64, u64) {
    let tag = wire::dtype_tag(dt);
    let (raw, t_out) = w.load_view(
        pv,
        &idxs,
        tok,
        &WireType::Tile(tag, vec![1, rn, ctx.dt_l]),
        true,
        ctx.lat,
    );
    let r = w.emit_reshape(raw, &WireType::Tile(tag, vec![rn, ctx.dt_l]));
    (r, t_out)
}

pub(super) fn mma_n(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    raw: u64,
    dt: DType,
    mma: TypeTag,
    rn: i64,
) -> u64 {
    if wire::dtype_tag(dt) == mma {
        raw
    } else {
        let f = w.cast_f32(raw, dt, &[rn, ctx.dt_l]);
        to_mma(w, f, mma, &[rn, ctx.dt_l])
    }
}

pub(super) fn mma_tile(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    raw: u64,
    dt: DType,
    mma: TypeTag,
) -> u64 {
    mma_n(w, ctx, raw, dt, mma, ctx.td_l)
}

pub(super) fn perm_n(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    raw: u64,
    dt: DType,
    mma: TypeTag,
    rn: i64,
) -> u64 {
    if wire::dtype_tag(dt) == mma {
        w.emit_permute(raw, &[1, 0], &WireType::Tile(mma, vec![ctx.dt_l, rn]))
    } else {
        let f = w.cast_f32(raw, dt, &[rn, ctx.dt_l]);
        let t = w.emit_permute(
            f,
            &[1, 0],
            &WireType::Tile(TypeTag::F32, vec![ctx.dt_l, rn]),
        );
        to_mma(w, t, mma, &[ctx.dt_l, rn])
    }
}

pub(super) fn perm_mma(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    raw: u64,
    dt: DType,
    mma: TypeTag,
) -> u64 {
    perm_n(w, ctx, raw, dt, mma, ctx.td_l)
}

pub(super) fn write_pv3(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    pv: u64,
    dt: DType,
    val_f32: u64,
    idxs: [u64; 3],
    tok: u64,
) -> u64 {
    let tag = wire::dtype_tag(dt);
    let val_c = w.cast_from(val_f32, dt, &[ctx.td_l, ctx.dt_l]);
    let val_3 = w.emit_reshape(val_c, &WireType::Tile(tag, vec![1, ctx.td_l, ctx.dt_l]));
    w.store_view(val_3, pv, &idxs, tok)
}

pub(super) fn read_pvr(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    pv: u64,
    head: u64,
    tile: u64,
    rn: i64,
    tok: u64,
) -> (u64, u64) {
    let row_ty = WireType::Tile(TypeTag::F32, vec![1, rn]);
    w.load_view(pv, &[head, tile], tok, &row_ty, true, ctx.lat)
}

pub(super) fn load_kvt(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    dims: [u64; 3],
    idxs: [u64; 3],
    tok: u64,
) -> (u64, u64) {
    let pv = make_pv3(w, ctx, buf, dt, dims, Some(wire::PAD_ZERO));
    read_pvn(w, ctx, pv, dt, idxs, ctx.td_l, tok)
}

pub(super) fn store_kvt(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    out: (usize, DType),
    val_f32: u64,
    dims: [u64; 3],
    idxs: [u64; 3],
    tok: u64,
) -> u64 {
    let pv = make_pv3(w, ctx, out.0, out.1, dims, None);
    write_pv3(w, ctx, pv, out.1, val_f32, idxs, tok)
}

pub(super) fn load_lse(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dims: (u64, u64),
    head: u64,
    q_tile: u64,
    tok: u64,
) -> (u64, u64) {
    let pv = make_pvr(w, ctx, buf, dims.0, dims.1, ctx.td_l);
    let (v_1d, t_out) = read_pvr(w, ctx, pv, head, q_tile, ctx.td_l, tok);
    let col_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    (w.emit_reshape(v_1d, &col_ty), t_out)
}

pub(super) fn finish_lse(
    w: &mut BodyWriter<'_>,
    m_f: u64,
    l_f: u64,
    dn_f: u64,
    td_l: i64,
) -> (u64, u64, u64) {
    let m_ty = WireType::Tile(TypeTag::F32, vec![td_l, 1]);
    let zero_m = w.splat_f32(0.0, &[td_l, 1]);
    let one_m = w.splat_f32(1.0, &[td_l, 1]);
    let l_pos = w.emit_cmpf(wire::PRED_GT, l_f, zero_m, &[td_l, 1]);
    let l_safe = w.emit_select(l_pos, l_f, one_m, &m_ty);
    let recip_l = w.emit_binf(Opcode::DivF, one_m, l_safe, &m_ty);
    let inv_l_m = w.emit_select(l_pos, recip_l, zero_m, &m_ty);
    let d_m = w.emit_binf(Opcode::MulF, dn_f, inv_l_m, &m_ty);
    let m_safe_f = w.emit_select(l_pos, m_f, zero_m, &m_ty);
    (m_safe_f, inv_l_m, d_m)
}

pub(super) fn span_sub(w: &mut BodyWriter<'_>, b_start: u64, b_end: u64, ctx: &PullCtx) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let span = w.emit_subi(b_end, b_start, &i32_0d);
    let pos = w.emit_cmpi(wire::PRED_GT, span, ctx.c0, &[]);
    let nn = w.emit_select(pos, span, ctx.c0, &i32_0d);
    w.emit_divi(nn, ctx.td_s, wire::ROUND_POSINF, &i32_0d)
}

pub(super) fn qb_span(w: &mut BodyWriter<'_>, ctx: &PullCtx, q0: u64) -> (u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let sq_m1 = w.emit_subi(ctx.sq_v, ctx.c1, &i32_0d);
    let td_m1 = w.const_i32(ctx.td_i - 1);
    let q_cand = w.emit_addi(q0, td_m1, &i32_0d);
    let sq_pos = w.emit_cmpi(wire::PRED_GT, sq_m1, ctx.c0, &[]);
    let sq_clamped = w.emit_select(sq_pos, sq_m1, ctx.c0, &i32_0d);
    let q_last = w.emit_mini(q_cand, sq_clamped, &i32_0d);
    let qb_lo = w.emit_divi(q0, ctx.bs_v, wire::ROUND_ZERO, &i32_0d);
    let qb_hi = w.emit_divi(q_last, ctx.bs_v, wire::ROUND_ZERO, &i32_0d);
    let qb_hi_p1 = w.emit_addi(qb_hi, ctx.c1, &i32_0d);
    (qb_lo, qb_hi_p1)
}

pub(super) fn split_slice(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    bounds: (u64, u64),
    dkh_v: u64,
    pid_z: u64,
) -> (u64, u64) {
    let (r0, r1) = bounds;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let sq_raw = w.emit_divi(dkh_v, ctx.h_safe, wire::ROUND_ZERO, &i32_0d);
    let sq_gt0 = w.emit_cmpi(wire::PRED_GT, sq_raw, ctx.c0, &[]);
    let sq_parts = w.emit_select(sq_gt0, sq_raw, ctx.c1, &i32_0d);
    let sp = w.emit_subi(pid_z, ctx.c1, &i32_0d);
    let rem_raw = w.emit_subi(r1, r0, &i32_0d);
    let rem_pos = w.emit_cmpi(wire::PRED_GT, rem_raw, ctx.c0, &[]);
    let rem = w.emit_select(rem_pos, rem_raw, ctx.c0, &i32_0d);
    let chunk = w.emit_divi(rem, sq_parts, wire::ROUND_POSINF, &i32_0d);
    let off = w.emit_muli(sp, chunk, &i32_0d);
    let lo_c = w.emit_addi(r0, off, &i32_0d);
    let lo = w.emit_mini(lo_c, r1, &i32_0d);
    let hi_c = w.emit_addi(lo, chunk, &i32_0d);
    let hi = w.emit_mini(hi_c, r1, &i32_0d);
    (lo, hi)
}
