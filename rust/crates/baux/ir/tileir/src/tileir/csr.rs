//! Binary Tile IR emitter for `Pattern::CsrAccum`.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, KernelSpec, Pattern, Shape};
use super::arith::{dim_val, param_val};
use super::mem::read_i32;
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct CsrCtx {
    dst_buf: usize,
    src_buf: usize,
    rows_buf: usize,
    src_dt: DType,
    dst_dt: DType,
    w_v: u64,
    v_v: u64,
    row_major: bool,
    tok_src: u64,
    scale_s: u64,
    wt: u64,
    cnt_v: u64,
    first_v: u64,
    tok_dst: u64,
    c0: u64,
    c1: u64,
}

fn csr_accum(w: &mut BodyWriter<'_>, cc: &CsrCtx, t_start: u64) -> (u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let src_tag = wire::dtype_tag(cc.src_dt);
    let tv_s = w.view_2d(cc.src_buf as u64, src_tag, cc.tok_src, cc.w_v);
    let pv_s = w.part_view(
        tv_s,
        &[1, 128],
        src_tag,
        &wire::DTWO,
        &wire::STWO,
        Some(wire::PAD_ZERO),
    );
    let vec_ty = WireType::Tile(TypeTag::F32, vec![128]);
    let acc0 = w.zero_tile(DType::F32, &[128]);
    let red = w.emit_for(
        cc.c0,
        cc.cnt_v,
        cc.c1,
        &[(acc0, vec_ty.clone()), (t_start, WireType::Token)],
        |w, p, iter| {
            let r_pos = w.emit_addi(cc.first_v, p, &i32_0d);
            let (row_p, t_r) = read_i32(w, cc.rows_buf as u64, r_pos, iter[1]);
            let (raw_s, t_s) = w.load_view(
                pv_s,
                &[row_p, cc.wt],
                t_r,
                &WireType::Tile(src_tag, vec![1, 128]),
                false,
                0,
            );
            let s_1d = w.emit_reshape(raw_s, &WireType::Tile(src_tag, vec![128]));
            let s_f32 = w.cast_f32(s_1d, cc.src_dt, &[128]);
            vec![w.emit_binf(Opcode::AddF, iter[0], s_f32, &vec_ty), t_s]
        },
    );
    (red[0], red[1])
}

fn csr_body(w: &mut BodyWriter<'_>, cc: &CsrCtx, t_start: u64) -> Vec<u64> {
    let (sum_f32, t_after) = csr_accum(w, cc, t_start);
    let vec_ty = WireType::Tile(TypeTag::F32, vec![128]);
    let dst_tag = wire::dtype_tag(cc.dst_dt);
    let sc_1d = w.bcast_scalar(cc.scale_s, TypeTag::F32, &[128]);
    let scaled = w.emit_binf(Opcode::MulF, sum_f32, sc_1d, &vec_ty);
    let (shape, at, rt) = if cc.row_major {
        (&[1, 128], [cc.tok_dst, cc.wt], vec![1, 128])
    } else {
        (&[128, 1], [cc.wt, cc.tok_dst], vec![128, 1])
    };
    let tv_d = if cc.row_major {
        w.view_2d(cc.dst_buf as u64, dst_tag, cc.v_v, cc.w_v)
    } else {
        w.view_2d(cc.dst_buf as u64, dst_tag, cc.w_v, cc.v_v)
    };
    let pv_d_rd = w.part_view(
        tv_d,
        shape,
        dst_tag,
        &wire::DTWO,
        &wire::STWO,
        Some(wire::PAD_ZERO),
    );
    let pv_d_wr = w.part_view(tv_d, shape, dst_tag, &wire::DTWO, &wire::STWO, None);
    let (d_raw, t_d) = w.load_view(
        pv_d_rd,
        &at,
        t_after,
        &WireType::Tile(dst_tag, rt.clone()),
        false,
        0,
    );
    let d_1d = w.emit_reshape(d_raw, &WireType::Tile(dst_tag, vec![128]));
    let d_f32 = w.cast_f32(d_1d, cc.dst_dt, &[128]);
    let upd = w.emit_binf(Opcode::AddF, d_f32, scaled, &vec_ty);
    let out_c = w.cast_from(upd, cc.dst_dt, &[128]);
    let out_2d = w.emit_reshape(out_c, &WireType::Tile(dst_tag, rt));
    vec![w.store_view(out_2d, pv_d_wr, &at, t_d)]
}

fn csr_slot(
    w: &mut BodyWriter<'_>,
    bufs: [usize; 3],
    w_v: u64,
    pid_x: u64,
    c01: (u64, u64),
    tok0: u64,
) -> [u64; 6] {
    let (c0, c1) = c01;
    let c128 = w.const_i32(128);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let n_wt_raw = w.emit_divi(w_v, c128, wire::ROUND_POSINF, &i32_0d);
    let n_wt_gt0 = w.emit_cmpi(wire::PRED_GT, n_wt_raw, c0, &[]);
    let n_wt = w.emit_select(n_wt_gt0, n_wt_raw, c1, &i32_0d);
    let slot = w.emit_divi(pid_x, n_wt, wire::ROUND_ZERO, &i32_0d);
    let wt = w.emit_remi(pid_x, n_wt, &i32_0d);
    let (cnt_v, tok1) = read_i32(w, bufs[0] as u64, slot, tok0);
    let (first_v, tok2) = read_i32(w, bufs[1] as u64, slot, tok1);
    let (tok_dst, tok3) = read_i32(w, bufs[2] as u64, slot, tok2);
    let has_cnt = w.emit_cmpi(wire::PRED_GT, cnt_v, c0, &[]);
    let trip = w.emit_select(has_cnt, c1, c0, &i32_0d);
    [wt, cnt_v, first_v, tok_dst, trip, tok3]
}

pub(super) fn emit_csr(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    _pid_y: u64,
    tok0: u64,
) {
    let Pattern::CsrAccum {
        width,
        vocab,
        dst_buf,
        uniq_buf,
        src_buf,
        off_buf,
        cnt_buf,
        rows_buf,
        scale_param,
        ..
    } = &spec.pattern
    else {
        return;
    };
    let (c0, c1) = (w.const_i32(0), w.const_i32(1));
    let (w_v, v_v) = (dim_val(w, spec, *width), dim_val(w, spec, *vocab));
    let sl = csr_slot(
        w,
        [*cnt_buf, *off_buf, *uniq_buf],
        w_v,
        pid_x,
        (c0, c1),
        tok0,
    );
    let tok_src = match spec.bufs[*src_buf].shape {
        Shape::Mat(t, _) => dim_val(w, spec, t),
        _ => w_v,
    };
    let cc = CsrCtx {
        dst_buf: *dst_buf,
        src_buf: *src_buf,
        rows_buf: *rows_buf,
        src_dt: spec.bufs[*src_buf].dtype,
        dst_dt: spec.bufs[*dst_buf].dtype,
        w_v,
        v_v,
        row_major: matches!(spec.bufs[*dst_buf].shape, Shape::Mat(r0, _) if r0.same_in(*vocab, &spec.dims)),
        tok_src,
        scale_s: param_val(w, spec, *scale_param),
        wt: sl[0],
        cnt_v: sl[1],
        first_v: sl[2],
        tok_dst: sl[3],
        c0,
        c1,
    };
    let _ = w.emit_for(c0, sl[4], c1, &[(sl[5], WireType::Token)], |w, _, it| {
        csr_body(w, &cc, it[0])
    });
}
