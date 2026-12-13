use super::ops::PISA_FANOUT;
use super::pack::{QueryMeta, gemm_row, pack_cols, push_tile};
use super::stream::gemm_quad;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::target::{CTRL_ACC, CTRL_LEN};
use baux_ir::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf};
use baux_semantics::real::simd4::FloatQuad as f32x4;

/// Packs gathered past PISA tokens `past_tok: [t, kvh * hd]` (`0..t`) and
/// current-chunk tokens `cur_h: [kvh * t, hd]` (`t..2*t`) into native-GQA
/// window `win_out: [kvh * 2 * t, hd]` with both `Select` branches strictly
/// bounds-safe on `[0..t)`.
#[must_use]
pub fn win_pack() -> KernelSpec {
    let (wkvt, t, kw, kvt, hd) = (
        Dim::Sym("wkvt"),
        Dim::Sym("t"),
        Dim::Sym("kw"),
        Dim::Sym("kvt"),
        Dim::Sym("hd"),
    );
    let kh = Expr::load(2, Expr::Row);
    let ti = Expr::load(3, Expr::Row);
    let is_cur = Expr::load(4, Expr::Row);
    let p_col = Expr::fma(kh.clone(), Expr::dim(hd), Expr::Col);
    let p_idx = Expr::fma(ti.clone(), Expr::dim(kw), p_col);
    let c_row = Expr::fma(kh, Expr::dim(t), ti);
    let c_idx = Expr::fma(c_row, Expr::dim(hd), Expr::Col);
    let val = Expr::sel(is_cur, Expr::load(1, c_idx), Expr::load(0, p_idx));
    KernelSpec {
        name: "win_pack",
        dims: vec!["wkvt", "t", "kw", "kvt", "hd"],
        bufs: vec![
            buf("past_tok", DType::F32, Shape::Mat(t, kw), Access::Read),
            buf("cur_h", DType::F32, Shape::Mat(kvt, hd), Access::Read),
            buf("w_kh", DType::U32, Shape::Vec(wkvt), Access::Read),
            buf("w_ti", DType::U32, Shape::Vec(wkvt), Access::Read),
            buf("w_cur", DType::F32, Shape::Vec(wkvt), Access::Read),
            buf("win_out", DType::F32, Shape::Mat(wkvt, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: wkvt,
            cols: hd,
            stores: vec![(5, val)],
        },
    }
}

/// On-device chunk gradient / scalar loss accumulator:
/// `acc = ctrl[CTRL_ACC] * acc + grad` (`CTRL_ACC == 0` initializes on first
/// chunk; `CTRL_ACC == 1` accumulates across subsequent chunks).
#[must_use]
pub fn grad_accum() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let af = Expr::load(2, Expr::ConstU32(CTRL_ACC as u32));
    KernelSpec {
        name: "grad_accum",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("acc", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, Expr::fma(af, Expr::mat(0), Expr::mat(1)))],
        },
    }
}

pub(crate) const fn chunk_bs(chunk_rows: u32, raw_bs: u32) -> u32 {
    let half = chunk_rows.div_ceil(2);
    let cap = if half == 0 { 1 } else { half };
    let mut bs = if raw_bs < cap { raw_bs } else { cap };
    if bs == 0 {
        bs = 1;
    }
    while bs > 1 && !chunk_rows.is_multiple_of(bs) {
        bs /= 2;
    }
    bs
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_quad(
    q_slice: &[f32],
    idxs: [usize; 4],
    kp_slice: &[[[f32; 4]; 4]],
    p0: usize,
    p1: usize,
    hd: usize,
    top_m: usize,
    l2_buf: &mut [[[f32x4; 4]; 8]; 4],
    q_top: &mut [(f32, u32)],
    meta: &mut [QueryMeta],
) {
    let m = p1 - p0;
    let ng = m.div_ceil(16);
    let (q0, q1, q2, q3) = (
        &q_slice[idxs[0] * hd..(idxs[0] + 1) * hd],
        &q_slice[idxs[1] * hd..(idxs[1] + 1) * hd],
        &q_slice[idxs[2] * hd..(idxs[2] + 1) * hd],
        &q_slice[idxs[3] * hd..(idxs[3] + 1) * hd],
    );
    for g in 0..ng {
        let sc = gemm_quad(q0, q1, q2, q3, &kp_slice[g * hd..(g + 1) * hd]);
        for r in 0..4 {
            l2_buf[r][g] = sc[r];
        }
    }
    for (r, &qid) in idxs.iter().enumerate() {
        let row = &mut q_top[qid * top_m..(qid + 1) * top_m];
        let qm = &mut meta[qid];
        let mut sv = f32x4::splat(0.0);
        for g in 0..ng {
            let p_base = p0 + g * 16;
            push_tile(
                l2_buf[r][g],
                p_base,
                (p1 - p_base).min(16),
                row,
                qm,
                &mut sv,
            );
        }
        let s_val = sv.reduce_sum();
        if s_val.is_finite() {
            qm.sum += s_val;
        }
        qm.eval += m;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_one(
    q_slice: &[f32],
    qid: usize,
    kp_slice: &[[[f32; 4]; 4]],
    p0: usize,
    p1: usize,
    hd: usize,
    top_m: usize,
    q_top: &mut [(f32, u32)],
    meta: &mut [QueryMeta],
) {
    let m = p1 - p0;
    let ng = m.div_ceil(16);
    let q0 = &q_slice[qid * hd..(qid + 1) * hd];
    let row = &mut q_top[qid * top_m..(qid + 1) * top_m];
    let qm = &mut meta[qid];
    let mut sv = f32x4::splat(0.0);
    for g in 0..ng {
        let sc = gemm_row(q0, &kp_slice[g * hd..(g + 1) * hd]);
        let p_base = p0 + g * 16;
        push_tile(sc, p_base, (p1 - p_base).min(16), row, qm, &mut sv);
    }
    let s_val = sv.reduce_sum();
    if s_val.is_finite() {
        qm.sum += s_val;
    }
    qm.eval += m;
}

/// Exact leaf scan over `0 .. past_total` in L1-resident `128`-leaf slabs using
/// the same `4 x 16` FMA microkernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_exact(
    q_blk: &[f32],
    k_blk: &[f32],
    qb_u: usize,
    past_u: usize,
    hd: usize,
    top_m: usize,
    q_top: &mut [(f32, u32)],
    meta: &mut [QueryMeta],
) {
    let slab = PISA_FANOUT as usize;
    let mut kp_buf: Vec<[[f32; 4]; 4]> = Vec::new();
    let mut l2_buf = [[[f32x4::splat(0.0); 4]; 8]; 4];
    let mut p0 = 0usize;
    while p0 < past_u {
        let p1 = (p0 + slab).min(past_u);
        let m = p1 - p0;
        let ng = m.div_ceil(16);
        pack_cols(&k_blk[p0 * hd..p1 * hd], m, hd, &mut kp_buf);
        let kp_slice = &kp_buf[..ng * hd];
        let mut qb = 0usize;
        while qb + 4 <= qb_u {
            scan_quad(
                q_blk,
                [qb, qb + 1, qb + 2, qb + 3],
                kp_slice,
                p0,
                p1,
                hd,
                top_m,
                &mut l2_buf,
                q_top,
                meta,
            );
            qb += 4;
        }
        while qb < qb_u {
            scan_one(q_blk, qb, kp_slice, p0, p1, hd, top_m, q_top, meta);
            qb += 1;
        }
        p0 = p1;
    }
}
