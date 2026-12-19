//! Binary Tile IR emitter for `Pattern::RaggedGemm` (grouped MoE GEMM).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, KernelSpec, Pattern, Shape};
use super::arith::{dim_val, param_val, to_mma};
use super::grid::ragged_tile;
use super::mem::{iota_2d, read_i32};
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct TileAddr {
    row_2d: u64,
    stride: u64,
    col_2d: u64,
    mask: u64,
    rows: i64,
    cols: i64,
}

struct RaggedCtx {
    bm_i: i32,
    bn_i: i32,
    bk_i: i32,
    bm_l: i64,
    bn_l: i64,
    bk_l: i64,
    trans_b: bool,
    accum: bool,
    a_buf: usize,
    b_buf: usize,
    c_buf: usize,
    tok_buf: usize,
    alpha_param: Option<usize>,
    a_dt: DType,
    b_dt: DType,
    c_dt: DType,
    mma_tag: TypeTag,
    lat: u32,
    e_v: u64,
    n_v: u64,
    k_v: u64,
    rows_a: u64,
    c0: u64,
    c1: u64,
    pid_x: u64,
}

fn tile_ptr(w: &mut BodyWriter<'_>, buf: usize, tag: TypeTag, addr: &TileAddr) -> u64 {
    let shape = [addr.rows, addr.cols];
    let i32_2d = WireType::Tile(TypeTag::I32, shape.into());
    let stride_2d = w.bcast_scalar(addr.stride, TypeTag::I32, &shape);
    let base = w.emit_muli(addr.row_2d, stride_2d, &i32_2d);
    let idx = w.emit_addi(base, addr.col_2d, &i32_2d);
    let ptr_b = w.bcast_ptr(buf as u64, tag, &shape);
    w.emit_offset(ptr_b, idx, &WireType::PtrTile(tag, shape.into()))
}

fn load_tile(
    w: &mut BodyWriter<'_>,
    buf: usize,
    dt: DType,
    addr: &TileAddr,
    tok: u64,
) -> (u64, u64) {
    let tag = wire::dtype_tag(dt);
    let shape = [addr.rows, addr.cols];
    let ptr = tile_ptr(w, buf, tag, addr);
    let pad = w.zero_tile(dt, &shape);
    let (raw, tok1) = w.load_masked(ptr, addr.mask, pad, tok, &WireType::Tile(tag, shape.into()));
    (w.cast_f32(raw, dt, &shape), tok1)
}

fn store_tile(
    w: &mut BodyWriter<'_>,
    buf: usize,
    dt: DType,
    val_f32: u64,
    addr: &TileAddr,
    tok: u64,
) -> u64 {
    let tag = wire::dtype_tag(dt);
    let shape = [addr.rows, addr.cols];
    let ptr = tile_ptr(w, buf, tag, addr);
    let val_c = w.cast_from(val_f32, dt, &shape);
    w.store_masked(ptr, val_c, addr.mask, tok)
}

fn ragged_scan(
    w: &mut BodyWriter<'_>,
    rc: &RaggedCtx,
    off_buf: usize,
    pid_y: u64,
    tok0: u64,
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    w.emit_for(
        rc.c0,
        rc.e_v,
        rc.c1,
        &[
            (rc.c0, i32_0d.clone()),
            (rc.c0, i32_0d.clone()),
            (rc.c0, i32_0d.clone()),
            (rc.c0, i32_0d.clone()),
            (rc.c0, i32_0d.clone()),
            (tok0, WireType::Token),
        ],
        |w, e, it| {
            let (st, t1) = read_i32(w, off_buf as u64, e, it[5]);
            let e_p1 = w.emit_addi(e, rc.c1, &i32_0d);
            let (en, t2) = read_i32(w, off_buf as u64, e_p1, t1);
            let diff = w.emit_subi(en, st, &i32_0d);
            let has_tok = w.emit_cmpi(wire::PRED_GT, diff, rc.c0, &[]);
            let cnt = w.emit_select(has_tok, diff, rc.c0, &i32_0d);
            let bm_s = w.const_i32(rc.bm_i);
            let nt = w.emit_divi(cnt, bm_s, wire::ROUND_POSINF, &i32_0d);
            let through = w.emit_addi(it[0], nt, &i32_0d);
            let not_found = w.emit_cmpi(wire::PRED_EQ, it[1], rc.c0, &[]);
            let in_range = w.emit_cmpi(wire::PRED_LT, pid_y, through, &[]);
            let hit = w.emit_andi(
                not_found,
                in_range,
                &WireType::Tile(TypeTag::I1, Vec::new()),
            );
            let local_t = w.emit_subi(pid_y, it[0], &i32_0d);
            let local_r = w.emit_muli(local_t, bm_s, &i32_0d);
            let cr_cand = w.emit_addi(st, local_r, &i32_0d);
            vec![
                through,
                w.emit_select(hit, rc.c1, it[1], &i32_0d),
                w.emit_select(hit, e, it[2], &i32_0d),
                w.emit_select(hit, cr_cand, it[3], &i32_0d),
                w.emit_select(hit, en, it[4], &i32_0d),
                t2,
            ]
        },
    )
}

struct RagLoop {
    expert: u64,
    tok_2d: u64,
    aok_2d: u64,
    k_iota: u64,
    k_lim: u64,
    pv_b: u64,
    bk_s: u64,
}

fn ragged_kstep(
    w: &mut BodyWriter<'_>,
    rc: &RaggedCtx,
    rl: &RagLoop,
    kt: u64,
    iter: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let a_shape = [rc.bm_l, rc.bk_l];
    let b_tag = wire::dtype_tag(rc.b_dt);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![rc.bm_l, rc.bn_l]);
    let k0_base = w.emit_muli(kt, rl.bk_s, &i32_0d);
    let k0_2d = w.bcast_scalar(k0_base, TypeTag::I32, &a_shape);
    let k_col = w.emit_addi(
        k0_2d,
        rl.k_iota,
        &WireType::Tile(TypeTag::I32, a_shape.into()),
    );
    let k_ok = w.emit_cmpi(wire::PRED_LT, k_col, rl.k_lim, &a_shape);
    let a_mask = w.emit_andi(
        rl.aok_2d,
        k_ok,
        &WireType::Tile(TypeTag::I1, a_shape.into()),
    );
    let a_addr = TileAddr {
        row_2d: rl.tok_2d,
        stride: rc.k_v,
        col_2d: k_col,
        mask: a_mask,
        rows: rc.bm_l,
        cols: rc.bk_l,
    };
    let (ta_f, t_a) = load_tile(w, rc.a_buf, rc.a_dt, &a_addr, iter[1]);
    let (tb_f, t_b) = if rc.trans_b {
        let (raw, tb_t) = w.load_view(
            rl.pv_b,
            &[rl.expert, rc.pid_x, kt],
            t_a,
            &WireType::Tile(b_tag, vec![1, rc.bn_l, rc.bk_l]),
            false,
            rc.lat,
        );
        let r = w.emit_reshape(raw, &WireType::Tile(b_tag, vec![rc.bn_l, rc.bk_l]));
        let rf = w.cast_f32(r, rc.b_dt, &[rc.bn_l, rc.bk_l]);
        (
            w.emit_permute(
                rf,
                &[1, 0],
                &WireType::Tile(TypeTag::F32, vec![rc.bk_l, rc.bn_l]),
            ),
            tb_t,
        )
    } else {
        let (raw, tb_t) = w.load_view(
            rl.pv_b,
            &[rl.expert, kt, rc.pid_x],
            t_a,
            &WireType::Tile(b_tag, vec![1, rc.bk_l, rc.bn_l]),
            false,
            rc.lat,
        );
        let r = w.emit_reshape(raw, &WireType::Tile(b_tag, vec![rc.bk_l, rc.bn_l]));
        (w.cast_f32(r, rc.b_dt, &[rc.bk_l, rc.bn_l]), tb_t)
    };
    let ta_m = to_mma(w, ta_f, rc.mma_tag, &[rc.bm_l, rc.bk_l]);
    let tb_m = to_mma(w, tb_f, rc.mma_tag, &[rc.bk_l, rc.bn_l]);
    vec![w.emit_mmaf(ta_m, tb_m, iter[0], &acc_ty), t_b]
}

fn ragged_store(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    rc: &RaggedCtx,
    bounds: (u64, u64),
    mut out_f32: u64,
    mut tok3: u64,
) -> u64 {
    let (cr, c_end) = bounds;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let acc_ty = WireType::Tile(TypeTag::F32, vec![rc.bm_l, rc.bn_l]);
    if let Some(ai) = rc.alpha_param {
        let a_s = param_val(w, spec, ai);
        let a_2d = w.bcast_scalar(a_s, TypeTag::F32, &[rc.bm_l, rc.bn_l]);
        out_f32 = w.emit_binf(Opcode::MulF, out_f32, a_2d, &acc_ty);
    }
    let c_shape = [rc.bm_l, rc.bn_l];
    let (rm_2d, cn_2d) = iota_2d(w, rc.bm_l, rc.bn_l);
    let cr_2d = w.bcast_scalar(cr, TypeTag::I32, &c_shape);
    let ce_2d = w.bcast_scalar(c_end, TypeTag::I32, &c_shape);
    let row_c = w.emit_addi(cr_2d, rm_2d, &WireType::Tile(TypeTag::I32, c_shape.into()));
    let rok_c = w.emit_cmpi(wire::PRED_LT, row_c, ce_2d, &c_shape);
    let bn_s = w.const_i32(rc.bn_i);
    let n0_base = w.emit_muli(rc.pid_x, bn_s, &i32_0d);
    let n0_2d = w.bcast_scalar(n0_base, TypeTag::I32, &c_shape);
    let col_c = w.emit_addi(n0_2d, cn_2d, &WireType::Tile(TypeTag::I32, c_shape.into()));
    let n_lim = w.bcast_scalar(rc.n_v, TypeTag::I32, &c_shape);
    let cok_c = w.emit_cmpi(wire::PRED_LT, col_c, n_lim, &c_shape);
    let c_mask = w.emit_andi(rok_c, cok_c, &WireType::Tile(TypeTag::I1, c_shape.into()));
    let c_addr = TileAddr {
        row_2d: row_c,
        stride: rc.n_v,
        col_2d: col_c,
        mask: c_mask,
        rows: rc.bm_l,
        cols: rc.bn_l,
    };
    if rc.accum {
        let (c_old, tok_c) = load_tile(w, rc.c_buf, rc.c_dt, &c_addr, tok3);
        tok3 = tok_c;
        out_f32 = w.emit_binf(Opcode::AddF, out_f32, c_old, &acc_ty);
    }
    store_tile(w, rc.c_buf, rc.c_dt, out_f32, &c_addr, tok3)
}

fn ragged_toks(
    w: &mut BodyWriter<'_>,
    rc: &RaggedCtx,
    cr: u64,
    c_end: u64,
    tok_in: u64,
) -> (u64, u64, u64) {
    let i32_1m = WireType::Tile(TypeTag::I32, vec![rc.bm_l]);
    let i1_1m = WireType::Tile(TypeTag::I1, vec![rc.bm_l]);
    let iota_m = w.emit_iota(rc.bm_l);
    let cr_1m = w.bcast_scalar(cr, TypeTag::I32, &[rc.bm_l]);
    let ce_1m = w.bcast_scalar(c_end, TypeTag::I32, &[rc.bm_l]);
    let rows_m = w.emit_addi(cr_1m, iota_m, &i32_1m);
    let row_ok_m = w.emit_cmpi(wire::PRED_LT, rows_m, ce_1m, &[rc.bm_l]);
    let ptr_t = w.bcast_ptr(rc.tok_buf as u64, TypeTag::I32, &[rc.bm_l]);
    let tok_ptr = w.emit_offset(
        ptr_t,
        rows_m,
        &WireType::PtrTile(TypeTag::I32, vec![rc.bm_l]),
    );
    let z_1m = w.splat_i32(0, &[rc.bm_l]);
    let (tok_row, tok2) = w.load_masked(tok_ptr, row_ok_m, z_1m, tok_in, &i32_1m);
    let a_ge0 = w.emit_cmpi(wire::PRED_GE, tok_row, z_1m, &[rc.bm_l]);
    let rows_a_1m = w.bcast_scalar(rc.rows_a, TypeTag::I32, &[rc.bm_l]);
    let a_lt = w.emit_cmpi(wire::PRED_LT, tok_row, rows_a_1m, &[rc.bm_l]);
    let a_in_bounds = w.emit_andi(a_ge0, a_lt, &i1_1m);
    let a_ok_m = w.emit_andi(row_ok_m, a_in_bounds, &i1_1m);
    let a_shape = [rc.bm_l, rc.bk_l];
    let tok_col = w.emit_reshape(tok_row, &WireType::Tile(TypeTag::I32, vec![rc.bm_l, 1]));
    let tok_2d = w.emit_bcast(tok_col, &WireType::Tile(TypeTag::I32, a_shape.into()));
    let aok_col = w.emit_reshape(a_ok_m, &WireType::Tile(TypeTag::I1, vec![rc.bm_l, 1]));
    let aok_2d = w.emit_bcast(aok_col, &WireType::Tile(TypeTag::I1, a_shape.into()));
    (tok_2d, aok_2d, tok2)
}

fn ragged_body(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    rc: &RaggedCtx,
    scan: &[u64],
    tok_in: u64,
) -> Vec<u64> {
    let (expert, cr, c_end) = (scan[2], scan[3], scan[4]);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let a_shape = [rc.bm_l, rc.bk_l];
    let (tok_2d, aok_2d, tok2) = ragged_toks(w, rc, cr, c_end, tok_in);
    let (_, k_iota) = iota_2d(w, rc.bm_l, rc.bk_l);
    let _ = w.splat_i32(rc.bk_i, &a_shape);
    let k_lim = w.bcast_scalar(rc.k_v, TypeTag::I32, &a_shape);
    let b_tag = wire::dtype_tag(rc.b_dt);
    let pad = Some(wire::PAD_ZERO);
    let pv_b = if rc.trans_b {
        let tv = w.view_3d(rc.b_buf as u64, b_tag, rc.e_v, rc.n_v, rc.k_v);
        w.part_view(
            tv,
            &[1, rc.bn_i, rc.bk_i],
            b_tag,
            &wire::DTHREE,
            &wire::STHREE,
            pad,
        )
    } else {
        let tv = w.view_3d(rc.b_buf as u64, b_tag, rc.e_v, rc.k_v, rc.n_v);
        w.part_view(
            tv,
            &[1, rc.bk_i, rc.bn_i],
            b_tag,
            &wire::DTHREE,
            &wire::STHREE,
            pad,
        )
    };
    let bk_s = w.const_i32(rc.bk_i);
    let n_kt = w.emit_divi(rc.k_v, bk_s, wire::ROUND_POSINF, &i32_0d);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![rc.bm_l, rc.bn_l]);
    let acc0 = w.zero_tile(DType::F32, &[rc.bm_l, rc.bn_l]);
    let rl = RagLoop {
        expert,
        tok_2d,
        aok_2d,
        k_iota,
        k_lim,
        pv_b,
        bk_s,
    };
    let k_loop = w.emit_for(
        rc.c0,
        n_kt,
        rc.c1,
        &[(acc0, acc_ty), (tok2, WireType::Token)],
        |w, kt, iter| ragged_kstep(w, rc, &rl, kt, iter),
    );
    vec![ragged_store(w, spec, rc, (cr, c_end), k_loop[0], k_loop[1])]
}

fn ragged_ctx(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64) -> Option<(RaggedCtx, usize)> {
    let Pattern::RaggedGemm {
        experts,
        tokens,
        n,
        k,
        trans_b,
        accum,
        a_buf,
        b_buf,
        c_buf,
        off_buf,
        tok_buf,
        alpha_param,
    } = &spec.pattern
    else {
        return None;
    };
    let (bm, bn, bk_raw) = ragged_tile(spec.schedule);
    let bk = if spec.schedule.hint == super::super::uop::OpHint::SplitK {
        bk_raw.min(64)
    } else {
        bk_raw
    };
    let a_dt = spec.bufs[*a_buf].dtype;
    let b_dt = spec.bufs[*b_buf].dtype;
    let e_v = dim_val(w, spec, *experts);
    let tok_v = dim_val(w, spec, *tokens);
    let n_v = dim_val(w, spec, *n);
    let k_v = dim_val(w, spec, *k);
    let rows_a = match spec.bufs[*a_buf].shape {
        Shape::Mat(r, _) => dim_val(w, spec, r),
        _ => tok_v,
    };
    let rc = RaggedCtx {
        bm_i: bm as i32,
        bn_i: bn as i32,
        bk_i: bk as i32,
        bm_l: bm as i64,
        bn_l: bn as i64,
        bk_l: bk as i64,
        trans_b: *trans_b,
        accum: *accum,
        a_buf: *a_buf,
        b_buf: *b_buf,
        c_buf: *c_buf,
        tok_buf: *tok_buf,
        alpha_param: *alpha_param,
        a_dt,
        b_dt,
        c_dt: spec.bufs[*c_buf].dtype,
        mma_tag: wire::mma_pair(a_dt, b_dt),
        lat: spec.schedule.load_latency.max(2),
        e_v,
        n_v,
        k_v,
        rows_a,
        c0: w.const_i32(0),
        c1: w.const_i32(1),
        pid_x,
    };
    Some((rc, *off_buf))
}

pub(super) fn emit_ragged(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    pid_y: u64,
    tok0: u64,
) {
    let Some((rc, off_buf)) = ragged_ctx(w, spec, pid_x) else {
        return;
    };
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let scan = ragged_scan(w, &rc, off_buf, pid_y, tok0);
    let found_gt0 = w.emit_cmpi(wire::PRED_GT, scan[1], rc.c0, &[]);
    let trip = w.emit_select(found_gt0, rc.c1, rc.c0, &i32_0d);
    let _ = w.emit_for(
        rc.c0,
        trip,
        rc.c1,
        &[(scan[5], WireType::Token)],
        |w, _, it| ragged_body(w, spec, &rc, &scan, it[0]),
    );
}
