//! Binary Tile IR emitter for `Pattern::Gemm` (batched, swizzled, split-K,
//! epilogue).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, Dim, Expr, KernelSpec, Pattern, Shape};
use super::arith::{dim_val, param_val};
use super::expr::{ExprCtx, ExprMode};
use super::grid::gemm_tile;
use super::lower::lower_expr;
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct GemmTile {
    bm_i: i32,
    bn_i: i32,
    bk_i: i32,
    bm_l: i64,
    bn_l: i64,
    bk_l: i64,
    a_dt: DType,
    b_dt: DType,
    c_dt: DType,
    lat: u32,
    trans_a: bool,
    trans_b: bool,
}

struct GemmViews {
    pv_a: u64,
    pv_b: u64,
    tv_c: u64,
    pv_c_wr: u64,
    a_tile_b: u64,
    b_tile_b: u64,
    k_a: u64,
    c0: u64,
    c1: u64,
}

struct GemmPost<'a> {
    m: Dim,
    n: Dim,
    m_v: u64,
    n_v: u64,
    tiles: [u64; 3],
    alpha_param: Option<usize>,
    accum: bool,
    epilogue: Option<&'a Expr>,
}

fn swizzle_mn(
    w: &mut BodyWriter<'_>,
    sw_log: u32,
    dims: (u64, u64),
    tile: (i32, i32),
    pid: (u64, u64),
) -> (u64, u64) {
    let (pid_x, pid_y) = pid;
    if sw_log == 0 {
        return (pid_y, pid_x);
    }
    let (m_v, n_v) = dims;
    let (bm_i, bn_i) = tile;
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let gm = 1i32 << sw_log.min(3);
    let bm_c = w.const_i32(bm_i);
    let bn_c = w.const_i32(bn_i);
    let num_m = w.emit_divi(m_v, bm_c, wire::ROUND_POSINF, &i32_0d);
    let num_n = w.emit_divi(n_v, bn_c, wire::ROUND_POSINF, &i32_0d);
    let gm_v = w.const_i32(gm);
    let in_grp_sz = w.emit_muli(gm_v, num_n, &i32_0d);
    let grp_id = w.emit_divi(pid_x, in_grp_sz, wire::ROUND_ZERO, &i32_0d);
    let first_m = w.emit_muli(grp_id, gm_v, &i32_0d);
    let rem_m = w.emit_subi(num_m, first_m, &i32_0d);
    let grp_m = w.emit_mini(rem_m, gm_v, &i32_0d);
    let in_grp = w.emit_remi(pid_x, in_grp_sz, &i32_0d);
    let off_m = w.emit_remi(in_grp, grp_m, &i32_0d);
    let tm_idx = w.emit_addi(first_m, off_m, &i32_0d);
    let tn_idx = w.emit_divi(in_grp, grp_m, wire::ROUND_ZERO, &i32_0d);
    (tm_idx, tn_idx)
}

fn mat_pv(
    w: &mut BodyWriter<'_>,
    ptr: u64,
    tag: TypeTag,
    dims: [u64; 3],
    tile: [i32; 3],
    pad: Option<u8>,
) -> (u64, u64) {
    let tv = w.view_3d(ptr, tag, dims[0], dims[1], dims[2]);
    let pv = w.part_view(tv, &tile, tag, &wire::DTHREE, &wire::STHREE, pad);
    (tv, pv)
}

fn gemm_views(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    gt: &GemmTile,
    bufs: [usize; 3],
    dims: [u64; 4],
    tile_b: u64,
) -> GemmViews {
    let (a_tag, b_tag, c_tag) = (
        wire::dtype_tag(gt.a_dt),
        wire::dtype_tag(gt.b_dt),
        wire::dtype_tag(gt.c_dt),
    );
    let d_div = w.dim_div;
    let m_a = w.assume_i32(dims[0], d_div);
    let n_a = w.assume_i32(dims[1], d_div);
    let k_a = w.assume_i32(dims[2], d_div);
    let a_ptr = w.assume_div(bufs[0] as u64, a_tag, 16);
    let b_ptr = w.assume_div(bufs[1] as u64, b_tag, 16);
    let c_ptr = w.assume_div(bufs[2] as u64, c_tag, 16);
    let (c0, c1) = (w.const_i32(0), w.const_i32(1));
    let (a_b, a_tb) = if matches!(spec.bufs[bufs[0]].shape, Shape::BatchedMat(..)) {
        (dims[3], tile_b)
    } else {
        (c1, c0)
    };
    let (b_b, b_tb) = if matches!(spec.bufs[bufs[1]].shape, Shape::BatchedMat(..)) {
        (dims[3], tile_b)
    } else {
        (c1, c0)
    };
    let (_, pv_a) = if gt.trans_a {
        mat_pv(
            w,
            a_ptr,
            a_tag,
            [a_b, k_a, m_a],
            [1, gt.bk_i, gt.bm_i],
            Some(wire::PAD_ZERO),
        )
    } else {
        mat_pv(
            w,
            a_ptr,
            a_tag,
            [a_b, m_a, k_a],
            [1, gt.bm_i, gt.bk_i],
            Some(wire::PAD_ZERO),
        )
    };
    let (_, pv_b) = if gt.trans_b {
        mat_pv(
            w,
            b_ptr,
            b_tag,
            [b_b, n_a, k_a],
            [1, gt.bn_i, gt.bk_i],
            Some(wire::PAD_ZERO),
        )
    } else {
        mat_pv(
            w,
            b_ptr,
            b_tag,
            [b_b, k_a, n_a],
            [1, gt.bk_i, gt.bn_i],
            Some(wire::PAD_ZERO),
        )
    };
    let (tv_c, pv_c_wr) = mat_pv(
        w,
        c_ptr,
        c_tag,
        [dims[3], m_a, n_a],
        [1, gt.bm_i, gt.bn_i],
        None,
    );
    GemmViews {
        pv_a,
        pv_b,
        tv_c,
        pv_c_wr,
        a_tile_b: a_tb,
        b_tile_b: b_tb,
        k_a,
        c0,
        c1,
    }
}

fn k_bounds(
    w: &mut BodyWriter<'_>,
    is_splitk: bool,
    gv: &GemmViews,
    bk_i: i32,
    tile_b: u64,
    b_v: u64,
) -> (u64, u64) {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let bk_c = w.const_i32(bk_i);
    let num_k = w.emit_divi(gv.k_a, bk_c, wire::ROUND_POSINF, &i32_0d);
    if !is_splitk {
        return (gv.c0, num_k);
    }
    let c64 = w.const_i32(64);
    let n_blk = w.emit_divi(gv.k_a, c64, wire::ROUND_POSINF, &i32_0d);
    let b_mul0 = w.emit_muli(tile_b, n_blk, &i32_0d);
    let blk0 = w.emit_divi(b_mul0, b_v, wire::ROUND_ZERO, &i32_0d);
    let tb1 = w.emit_addi(tile_b, gv.c1, &i32_0d);
    let b_mul1 = w.emit_muli(tb1, n_blk, &i32_0d);
    let blk1 = w.emit_divi(b_mul1, b_v, wire::ROUND_ZERO, &i32_0d);
    let scale_k = w.const_i32(64 / bk_i);
    let ks_raw = w.emit_muli(blk0, scale_k, &i32_0d);
    let ke_raw = w.emit_muli(blk1, scale_k, &i32_0d);
    (
        w.emit_mini(ks_raw, num_k, &i32_0d),
        w.emit_mini(ke_raw, num_k, &i32_0d),
    )
}

fn load_mat(
    w: &mut BodyWriter<'_>,
    pv: u64,
    idxs: [u64; 3],
    cfg: (TypeTag, (i64, i64), bool, u32),
    tok0: u64,
) -> u64 {
    let (tag, (r0, r1), trans, lat) = cfg;
    if trans {
        let (raw, _) = w.load_view(
            pv,
            &idxs,
            tok0,
            &WireType::Tile(tag, vec![1, r1, r0]),
            true,
            lat,
        );
        let r = w.emit_reshape(raw, &WireType::Tile(tag, vec![r1, r0]));
        w.emit_permute(r, &[1, 0], &WireType::Tile(tag, vec![r0, r1]))
    } else {
        let (raw, _) = w.load_view(
            pv,
            &idxs,
            tok0,
            &WireType::Tile(tag, vec![1, r0, r1]),
            true,
            lat,
        );
        w.emit_reshape(raw, &WireType::Tile(tag, vec![r0, r1]))
    }
}

fn gemm_kstep(
    w: &mut BodyWriter<'_>,
    gt: &GemmTile,
    gv: &GemmViews,
    tiles: (u64, u64, u64),
    acc_cur: u64,
    tok0: u64,
) -> u64 {
    let (tile_m, tile_n, k_idx) = tiles;
    let a_tag = wire::dtype_tag(gt.a_dt);
    let b_tag = wire::dtype_tag(gt.b_dt);
    let a_idx = if gt.trans_a {
        [gv.a_tile_b, k_idx, tile_m]
    } else {
        [gv.a_tile_b, tile_m, k_idx]
    };
    let b_idx = if gt.trans_b {
        [gv.b_tile_b, tile_n, k_idx]
    } else {
        [gv.b_tile_b, k_idx, tile_n]
    };
    let ta_raw = load_mat(
        w,
        gv.pv_a,
        a_idx,
        (a_tag, (gt.bm_l, gt.bk_l), gt.trans_a, gt.lat),
        tok0,
    );
    let tb_raw = load_mat(
        w,
        gv.pv_b,
        b_idx,
        (b_tag, (gt.bk_l, gt.bn_l), gt.trans_b, gt.lat),
        tok0,
    );
    let mma_low = gt.a_dt == gt.b_dt && matches!(gt.a_dt, DType::F16 | DType::Bf16);
    let (ta, tb) = if mma_low {
        (ta_raw, tb_raw)
    } else {
        let a_f32 = w.cast_f32(ta_raw, gt.a_dt, &[gt.bm_l, gt.bk_l]);
        let b_f32 = w.cast_f32(tb_raw, gt.b_dt, &[gt.bk_l, gt.bn_l]);
        let ta_tf = w.emit_ftof(
            a_f32,
            &WireType::Tile(TypeTag::TF32, vec![gt.bm_l, gt.bk_l]),
        );
        let tb_tf = w.emit_ftof(
            b_f32,
            &WireType::Tile(TypeTag::TF32, vec![gt.bk_l, gt.bn_l]),
        );
        (ta_tf, tb_tf)
    };
    let acc_ty = WireType::Tile(TypeTag::F32, vec![gt.bm_l, gt.bn_l]);
    w.emit_mmaf(ta, tb, acc_cur, &acc_ty)
}

fn gemm_finish(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    gt: &GemmTile,
    gv: &GemmViews,
    post: &GemmPost<'_>,
    acc_tok: (u64, u64),
) {
    let [tile_b, tile_m, tile_n] = post.tiles;
    let (mut out, mut tok) = acc_tok;
    let acc_ty = WireType::Tile(TypeTag::F32, vec![gt.bm_l, gt.bn_l]);
    let c_tag = wire::dtype_tag(gt.c_dt);

    if let Some(ap) = post.alpha_param {
        let a_s = param_val(w, spec, ap);
        let a_tile = w.bcast_scalar(a_s, TypeTag::F32, &[gt.bm_l, gt.bn_l]);
        out = w.emit_binf(Opcode::MulF, out, a_tile, &acc_ty);
    }
    if post.accum {
        let pv_c_rd = w.part_view(
            gv.tv_c,
            &[1, gt.bm_i, gt.bn_i],
            c_tag,
            &wire::DTHREE,
            &wire::STHREE,
            Some(wire::PAD_ZERO),
        );
        let (c_raw, tok_c) = w.load_view(
            pv_c_rd,
            &[tile_b, tile_m, tile_n],
            tok,
            &WireType::Tile(c_tag, vec![1, gt.bm_l, gt.bn_l]),
            true,
            gt.lat,
        );
        tok = tok_c;
        let c_2d = w.emit_reshape(c_raw, &WireType::Tile(c_tag, vec![gt.bm_l, gt.bn_l]));
        let c_f32 = w.cast_f32(c_2d, gt.c_dt, &[gt.bm_l, gt.bn_l]);
        out = w.emit_binf(Opcode::AddF, c_f32, out, &acc_ty);
    }
    if let Some(ep) = post.epilogue {
        let mut ctx = ExprCtx::new(
            vec![gt.bm_l, gt.bn_l],
            ExprMode::Tile2d {
                tm: gt.bm_l,
                tn: gt.bn_l,
                rows: post.m,
                cols: post.n,
                m_v: post.m_v,
                n_v: post.n_v,
                batch: Some(tile_b),
                tile_m,
                tile_n,
                lat: 0,
            },
            tok,
            None,
            Some(out),
        );
        out = lower_expr(w, spec, &mut ctx, ep);
        tok = ctx.tok;
    }
    let out_c = w.cast_from(out, gt.c_dt, &[gt.bm_l, gt.bn_l]);
    let out_3d = w.emit_reshape(out_c, &WireType::Tile(c_tag, vec![1, gt.bm_l, gt.bn_l]));
    let _ = w.store_view(out_3d, gv.pv_c_wr, &[tile_b, tile_m, tile_n], tok);
}

fn make_gtile(spec: &KernelSpec, bufs: [usize; 3], trans: (bool, bool)) -> (GemmTile, bool) {
    let is_splitk = spec.schedule.hint == super::super::uop::OpHint::SplitK;
    let (bm, bn, bk_raw) = gemm_tile(spec.schedule);
    let bk = if is_splitk { bk_raw.min(64) } else { bk_raw };
    let gt = GemmTile {
        bm_i: bm as i32,
        bn_i: bn as i32,
        bk_i: bk as i32,
        bm_l: bm as i64,
        bn_l: bn as i64,
        bk_l: bk as i64,
        a_dt: spec.bufs[bufs[0]].dtype,
        b_dt: spec.bufs[bufs[1]].dtype,
        c_dt: spec.bufs[bufs[2]].dtype,
        lat: spec.schedule.load_latency,
        trans_a: trans.0,
        trans_b: trans.1,
    };
    (gt, is_splitk)
}

pub(super) fn emit_gemm(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    pid_y: u64,
    pid_z: u64,
    tok0: u64,
) {
    let Pattern::Gemm {
        m,
        n,
        k,
        batch,
        trans_a,
        trans_b,
        accum,
        a_buf,
        b_buf,
        c_buf,
        alpha_param,
        epilogue,
    } = &spec.pattern
    else {
        return;
    };
    let (gt, is_splitk) = make_gtile(spec, [*a_buf, *b_buf, *c_buf], (*trans_a, *trans_b));
    let dims = [
        dim_val(w, spec, *m),
        dim_val(w, spec, *n),
        dim_val(w, spec, *k),
        dim_val(w, spec, *batch),
    ];
    let (tile_m, tile_n) = swizzle_mn(
        w,
        spec.schedule.swizzle_log,
        (dims[0], dims[1]),
        (gt.bm_i, gt.bn_i),
        (pid_x, pid_y),
    );
    let gv = gemm_views(w, spec, &gt, [*a_buf, *b_buf, *c_buf], dims, pid_z);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![gt.bm_l, gt.bn_l]);
    let acc0 = w.zero_tile(DType::F32, &[gt.bm_l, gt.bn_l]);
    let (k_start, k_end) = k_bounds(w, is_splitk, &gv, gt.bk_i, pid_z, dims[3]);

    // Read-only A/B K-loop: keep `tok0` loop-invariant so A and B issue
    // concurrently and `tileiras` can software-pipeline TMA + WGMMA stages.
    let loop_out = w.emit_for(
        k_start,
        k_end,
        gv.c1,
        &[(acc0, acc_ty)],
        |w, k_idx, iter| {
            vec![gemm_kstep(
                w,
                &gt,
                &gv,
                (tile_m, tile_n, k_idx),
                iter[0],
                tok0,
            )]
        },
    );
    let post = GemmPost {
        m: *m,
        n: *n,
        m_v: dims[0],
        n_v: dims[1],
        tiles: [pid_z, tile_m, tile_n],
        alpha_param: *alpha_param,
        accum: *accum,
        epilogue: epilogue.as_ref(),
    };
    gemm_finish(w, spec, &gt, &gv, &post, (loop_out[0], tok0));
}
