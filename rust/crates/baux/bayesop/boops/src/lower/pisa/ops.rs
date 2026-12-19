use ::executor::target::{CTRL_ACC, CTRL_LEN, CTRL_SCALE};
use ::uop::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, buf, sp,
};
use alloc::vec;
use alloc::vec::Vec;
use semantics::real::simd4::FloatQuad as f32x4;

pub fn c(v: f32) -> Expr {
    Expr::c(v)
}

/// Merges intra-chunk credit `dk_win[kh, t + ti, c]` with accumulated future
/// cross-chunk credit `ctrl[CTRL_ACC] * dk_cross[ti, kh * hd + c]` into
/// `dk_cur: [kvh * t, hd]` for `dqkv_join`.
#[must_use]
pub fn dkv_cur() -> KernelSpec {
    let (kvt, hd, wkvt, wseq, t, kw) = (
        Dim::Sym("kvt"),
        Dim::Sym("hd"),
        Dim::Sym("wkvt"),
        Dim::Sym("wseq"),
        Dim::Sym("t"),
        Dim::Sym("kw"),
    );
    let clen = Dim::Lit(CTRL_LEN as u32);
    let kh = Expr::load(2, Expr::Row);
    let ti = Expr::load(3, Expr::Row);
    let acc = Expr::load(4, Expr::ConstU32(CTRL_ACC as u32));
    let w_row = Expr::add(
        Expr::fma(kh.clone(), Expr::dim(wseq), Expr::dim(t)),
        ti.clone(),
    );
    let w_idx = Expr::fma(w_row, Expr::dim(hd), Expr::Col);
    let intra = Expr::load(0, w_idx);
    let cr_col = Expr::fma(kh, Expr::dim(hd), Expr::Col);
    let cr_idx = Expr::fma(ti, Expr::dim(kw), cr_col);
    let cross = Expr::load(1, cr_idx);
    KernelSpec {
        name: "dkv_cur",
        dims: vec!["kvt", "hd", "wkvt", "wseq", "t", "kw"],
        bufs: vec![
            buf("dk_win", DType::F32, Shape::Mat(wkvt, hd), Access::Read),
            buf("dk_cross", DType::F32, Shape::Mat(t, kw), Access::Read),
            buf("kv_h", DType::U32, Shape::Vec(kvt), Access::Read),
            buf("kv_t", DType::U32, Shape::Vec(kvt), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("dk_cur", DType::F32, Shape::Mat(kvt, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: kvt,
            cols: hd,
            stores: vec![(5, Expr::fma(acc, cross, intra))],
        },
    }
}

/// Streaming pre-commit spike guard gated by `ctrl[CTRL_SCALE]`:
/// when `ctrl[CTRL_SCALE] > 0` (final reverse chunk `c == 0`), evaluates the
/// spike guard over accumulated full-sequence mean NLL `loss_acc * inv_ctx` and
/// emits `scale in {0, 1}`; on intermediate reverse chunks (`c > 0`), preserves
fn guard_cand(loss: Expr, ema: Expr, bk: Expr, acc: Expr) -> (Expr, Expr, Expr, Expr) {
    let (beta, spike, floor) = (Expr::Param(1), Expr::Param(2), Expr::Param(3));
    let limit = Expr::mul(spike, Expr::max(ema.clone(), floor));
    let is_warm = Expr::sel(acc.clone(), c(1.0), c(0.0));
    let is_fin = Expr::sel(
        Expr::add(Expr::sub(loss.clone(), loss.clone()), c(1.0)),
        c(1.0),
        c(0.0),
    );
    let is_hi = Expr::mul(
        is_warm,
        Expr::sel(Expr::sub(loss.clone(), limit), c(1.0), c(0.0)),
    );
    let is_spike = Expr::sub(c(1.0), Expr::mul(is_fin.clone(), Expr::sub(c(1.0), is_hi)));
    let cand_ema = Expr::sel(
        is_fin.clone(),
        Expr::sel(
            acc.clone(),
            Expr::sel(
                is_spike.clone(),
                ema.clone(),
                Expr::fma(
                    beta.clone(),
                    ema.clone(),
                    Expr::mul(Expr::sub(c(1.0), beta), loss.clone()),
                ),
            ),
            loss,
        ),
        ema,
    );
    let cand_bk = Expr::add(bk, is_spike.clone());
    let cand_scale = Expr::sub(c(1.0), is_spike);
    let cand_acc = Expr::sel(is_fin, c(1.0), acc);
    (cand_ema, cand_bk, cand_scale, cand_acc)
}

/// `(ema, bk, acc)` bit-identically and writes `scale = 0.0` so weights stay
/// invariant during activation rematerialization.
#[must_use]
pub fn stream_guard() -> KernelSpec {
    let one = Dim::Lit(1);
    let clen = Dim::Lit(CTRL_LEN as u32);
    let loss = Expr::mul(Expr::BufElem(0), Expr::Param(0));
    let (ema, bk, acc) = (Expr::BufElem(1), Expr::BufElem(2), Expr::BufElem(4));
    let commit = Expr::load(5, Expr::ConstU32(CTRL_SCALE as u32));
    let (cand_ema, cand_bk, cand_scale, cand_acc) =
        guard_cand(loss, ema.clone(), bk.clone(), acc.clone());
    let next_ema = Expr::sel(commit.clone(), cand_ema, ema);
    let next_bk = Expr::sel(commit.clone(), cand_bk, bk);
    let next_scale = Expr::sel(commit.clone(), cand_scale, c(0.0));
    let next_acc = Expr::sel(commit, cand_acc, acc);
    KernelSpec {
        name: "stream_guard",
        dims: vec![],
        bufs: vec![
            buf("loss_sum", DType::F32, Shape::Vec(one), Access::Read),
            buf("ema", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("bk", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("scale", DType::F32, Shape::Vec(one), Access::Write),
            buf("acc", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
        ],
        scalars: vec![sp("inv_ctx"), sp("beta"), sp("spike"), sp("floor")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: one,
            cols: one,
            stores: vec![(1, next_ema), (2, next_bk), (3, next_scale), (4, next_acc)],
        },
    }
}

/// Builds the static `(blk_off, red_off)` `U32` index tables for [`blk_kmean`]
/// and [`blk_qmean`] over head-major `[heads * t, hd]` tensors (`t = q_blocks *
/// bs`):
/// - `blk_off[qb] = qb * bs` (`len = q_blocks`)
/// - `red_off[h * bs + off] = h * t + off` (`len = heads * bs`)
#[must_use]
pub fn blk_tables(heads: u32, t: u32, bs: u32) -> (Vec<u32>, Vec<u32>) {
    let bs = bs.max(1);
    let q_blocks = (t / bs).max(1);
    let mut blk_off = Vec::with_capacity(q_blocks as usize);
    for qb in 0..q_blocks {
        blk_off.push(qb * bs);
    }
    let hbs = heads.saturating_mul(bs);
    let mut red_off = Vec::with_capacity(hbs as usize);
    for h in 0..heads {
        let base = h * t;
        for off in 0..bs {
            red_off.push(base + off);
        }
    }
    (blk_off, red_off)
}

fn blk_mean(name: &'static str, src: &'static str) -> KernelSpec {
    let (qb, hbs, hd, ht) = (
        Dim::Sym("qb"),
        Dim::Sym("hbs"),
        Dim::Sym("hd"),
        Dim::Sym("ht"),
    );
    let row_off = Expr::add(Expr::mat(1), Expr::mat(2));
    // AxisReduce exposes `Row = outer * inner + j`, not the inner coordinate.
    // Recover `j` explicitly instead of compensating with a bogus block offset.
    let outer = Expr::div(Expr::Row, Expr::dim(hd));
    let inner = Expr::sub(Expr::Row, Expr::mul(outer, Expr::dim(hd)));
    let idx = Expr::fma(row_off, Expr::dim(hd), inner);
    let val = Expr::mul(Expr::load(0, idx), Expr::Param(0));
    KernelSpec {
        name,
        dims: vec!["qb", "hbs", "hd", "ht"],
        bufs: vec![
            buf(src, DType::F32, Shape::Mat(ht, hd), Access::Read),
            buf("blk_off", DType::U32, Shape::Vec(qb), Access::Read),
            buf("red_off", DType::U32, Shape::Vec(hbs), Access::Read),
            buf("out", DType::F32, Shape::Mat(qb, hd), Access::Write),
        ],
        scalars: vec![sp("inv_cnt")],
        schedule: TileSchedule::default(),
        pattern: Pattern::AxisReduce {
            outer: qb,
            reduce: hbs,
            inner: hd,
            ops: vec![ReduceOp::Sum],
            map_in: vec![val],
            out_bufs: vec![3],
        },
    }
}

/// On-device block-summary key pooling: reduces head-major `k: [kvh * t, hd]`
/// (`[h * t + pos, d]`) across `kvh` KV heads and `bs` tokens per block into
/// `k_blk: [q_blocks, hd]` (`F32`, mean over `kvh * bs` vectors via scalar
/// `inv_cnt = 1.0 / (kvh * bs)`). Supports `F32`, `Bf16`, or `F16` inputs on
/// CPU, Metal, and CUDA TileIR.
#[must_use]
pub fn blk_kmean() -> KernelSpec {
    blk_mean("blk_kmean", "k")
}

/// On-device block-summary query pooling: reduces head-major `q: [qh * t, hd]`
/// (`[h * t + pos, d]`) across `qh` query heads and `bs` tokens per block into
/// `q_blk: [q_blocks, hd]` (`F32`, mean over `qh * bs` vectors via scalar
/// `inv_cnt = 1.0 / (qh * bs)`). Supports `F32`, `Bf16`, or `F16` inputs on
/// CPU, Metal, and CUDA TileIR.
#[must_use]
pub fn blk_qmean() -> KernelSpec {
    blk_mean("blk_qmean", "q")
}

pub const PISA_FANOUT: u32 = 128;

fn box_minmax(k_blk: &[f32], p0: usize, p1: usize, hd: usize, kmin: &mut [f32], kmax: &mut [f32]) {
    let first = &k_blk[p0 * hd..(p0 + 1) * hd];
    kmin.copy_from_slice(first);
    kmax.copy_from_slice(first);
    for p in (p0 + 1)..p1 {
        let row = &k_blk[p * hd..(p + 1) * hd];
        let (rc, rr) = row.as_chunks::<4>();
        let (lnc, lnr) = kmin.as_chunks_mut::<4>();
        let (hxc, hxr) = kmax.as_chunks_mut::<4>();
        for i in 0..rc.len() {
            let v = f32x4::from_array(rc[i]);
            lnc[i] = f32x4::from_array(lnc[i]).simd_min(v).to_array();
            hxc[i] = f32x4::from_array(hxc[i]).simd_max(v).to_array();
        }
        for i in 0..rr.len() {
            let v = rr[i];
            if v < lnr[i] {
                lnr[i] = v;
            }
            if v > hxr[i] {
                hxr[i] = v;
            }
        }
    }
}

fn pack_leaf(k_blk: &[f32], p0: usize, p1: usize, hd: usize, k_p: &mut [[[f32; 4]; 4]]) {
    let g0 = p0 / 16;
    let ng_s = (p1 - p0).div_ceil(16);
    for lg in 0..ng_s {
        let base_r = p0 + lg * 16;
        let valid = (p1 - base_r).min(16);
        let pdst = &mut k_p[(g0 + lg) * hd..(g0 + lg + 1) * hd];
        for d in 0..hd {
            let mut cell = [[0.0f32; 4]; 4];
            if valid == 16 {
                for (bb, row) in cell.iter_mut().enumerate() {
                    let rb = base_r + bb * 4;
                    *row = [
                        k_blk[rb * hd + d],
                        k_blk[(rb + 1) * hd + d],
                        k_blk[(rb + 2) * hd + d],
                        k_blk[(rb + 3) * hd + d],
                    ];
                }
            } else {
                for cc in 0..valid {
                    cell[cc / 4][cc % 4] = k_blk[(base_r + cc) * hd + d];
                }
            }
            pdst[d] = cell;
        }
    }
}

/// Builds per-superblock `[center; radius]` envelopes (`fanout = 128`) packed
/// into 16-column tiles for the admissible Quest upper bound (Tang et al., ICML
/// 2024, arXiv:2406.10774):
/// `U(q, s) = [q; |q|] . [c_s; r_s] = sum_d max(q_d * m_{s,d}, q_d * M_{s,d})
/// >= max_{p in B_s} (q . k_p)`, alongside column-packed leaves `k_p` when
/// `pack_all` is true.
type BoxTiles = (Vec<[[f32; 4]; 4]>, Vec<[[f32; 4]; 4]>, usize);

pub fn build_boxes(k_blk: &[f32], past_total: usize, hd: usize, pack_all: bool) -> BoxTiles {
    let fan = PISA_FANOUT as usize;
    let n_sup = past_total.div_ceil(fan);
    let hd2 = hd * 2;
    let mut sup_p = vec![[[0.0f32; 4]; 4]; n_sup.div_ceil(16) * hd2];
    let mut k_p = if pack_all {
        vec![[[0.0f32; 4]; 4]; past_total.div_ceil(16) * hd]
    } else {
        Vec::new()
    };
    let mut kmin = vec![0.0f32; hd];
    let mut kmax = vec![0.0f32; hd];
    for s in 0..n_sup {
        let p0 = s * fan;
        let p1 = (p0 + fan).min(past_total);
        box_minmax(k_blk, p0, p1, hd, &mut kmin, &mut kmax);
        let (g, lane) = (s / 16, s % 16);
        let (b, c) = (lane / 4, lane % 4);
        let dst = &mut sup_p[g * hd2..(g + 1) * hd2];
        for d in 0..hd {
            let (lo, hi) = (kmin[d], kmax[d]);
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                dst[d][b][c] = 0.5 * (hi + lo);
                dst[hd + d][b][c] = 0.5 * (hi - lo);
            }
        }
        if pack_all {
            pack_leaf(k_blk, p0, p1, hd, &mut k_p);
        }
    }
    (sup_p, k_p, n_sup)
}

/// Extracts native-GQA `(k, v): [kvh * t, hd]` (`BatchedMat(kvh, t, hd)`) with
/// exact YaRN rotary embeddings on `k` from fused `qkv: [t, qc]`.
#[must_use]
pub fn kv_split() -> KernelSpec {
    let (kvt, t, qc, qh, kvh, hd) = (
        Dim::Sym("kvt"),
        Dim::Sym("t"),
        Dim::Sym("qc"),
        Dim::Sym("qh"),
        Dim::Sym("kvh"),
        Dim::Sym("hd"),
    );
    let kh_i = Expr::load(1, Expr::Row);
    let t_i = Expr::load(2, Expr::Row);
    let pc = Expr::load(3, Expr::Col);
    let sgn = Expr::load(4, Expr::Col);
    let r_idx = Expr::fma(t_i.clone(), Expr::dim(hd), Expr::Col);
    let cs = Expr::load(5, r_idx.clone());
    let sn = Expr::load(6, r_idx);
    let row_off = Expr::mul(t_i, Expr::dim(qc));
    let k_h = Expr::add(Expr::dim(qh), kh_i.clone());
    let k_off = Expr::add(row_off.clone(), Expr::mul(k_h, Expr::dim(hd)));
    let kx = Expr::load(0, Expr::add(k_off.clone(), Expr::Col));
    let kp = Expr::load(0, Expr::add(k_off, pc));
    let k_rot = Expr::fma(kx, cs, Expr::mul(sgn, Expr::mul(kp, sn)));
    let v_h = Expr::add(Expr::add(Expr::dim(qh), Expr::dim(kvh)), kh_i);
    let v_off = Expr::add(row_off, Expr::mul(v_h, Expr::dim(hd)));
    let vx = Expr::load(0, Expr::add(v_off, Expr::Col));
    KernelSpec {
        name: "kv_split",
        dims: vec!["kvt", "t", "qc", "qh", "kvh", "hd"],
        bufs: vec![
            buf("qkv", DType::F32, Shape::Mat(t, qc), Access::Read),
            buf("kv_h", DType::U32, Shape::Vec(kvt), Access::Read),
            buf("kv_t", DType::U32, Shape::Vec(kvt), Access::Read),
            buf("pair_c", DType::U32, Shape::Vec(hd), Access::Read),
            buf("pair_s", DType::F32, Shape::Vec(hd), Access::Read),
            buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("k", DType::F32, Shape::Mat(kvt, hd), Access::Write),
            buf("v", DType::F32, Shape::Mat(kvt, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: kvt,
            cols: hd,
            stores: vec![(7, k_rot), (8, vx)],
        },
    }
}

/// PISA causal block-selection tables (`sel: [q_blocks, sel_k]`,
/// `cnt: [q_blocks]`) for single-chunk `BlockSparseAttn` / `SparseAttnPull`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PisaBatch {
    pub block_size: u32,
    pub sel_k: u32,
    pub q_blocks: u32,
    pub sel: Vec<u32>,
    pub cnt: Vec<u32>,
    pub rev_off: Vec<u32>,
    pub rev_q: Vec<u32>,
}

pub fn pisa_rev(
    sel: &[u32],
    cnt: &[u32],
    q_blocks: u32,
    kv_blocks: u32,
    sel_k: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut counts = vec![0u32; kv_blocks as usize];
    for (qb, &cnt_q) in cnt.iter().enumerate().take(q_blocks as usize) {
        let c = cnt_q as usize;
        let row_off = qb * (sel_k as usize);
        for &kv_u in &sel[row_off..row_off + c] {
            let kv = kv_u as usize;
            if kv < counts.len() {
                counts[kv] += 1;
            }
        }
    }
    let mut rev_off = Vec::with_capacity(kv_blocks as usize + 1);
    let mut acc = 0u32;
    rev_off.push(0);
    for &c in &counts {
        acc += c;
        rev_off.push(acc);
    }
    let mut rev_q = vec![0u32; (q_blocks * sel_k) as usize];
    let mut cursor = rev_off[..kv_blocks as usize].to_vec();
    for (qb, &cnt_q) in cnt.iter().enumerate().take(q_blocks as usize) {
        let c = cnt_q as usize;
        let row_off = qb * (sel_k as usize);
        for &kv_u in &sel[row_off..row_off + c] {
            let kv = kv_u as usize;
            if kv < cursor.len() {
                let pos = cursor[kv] as usize;
                rev_q[pos] = qb as u32;
                cursor[kv] += 1;
            }
        }
    }
    (rev_off, rev_q)
}

/// Synthesizes static causal sink + trailing local-window block indices
/// (block `0` and the `sel_k - 1` immediately preceding contiguous blocks).
/// This is NOT content-routed or hierarchical PISA (`[TQP+26]`) and contains
/// no strided landmarks.
#[must_use]
pub fn local_window(seq: u32, raw_bs: u32, raw_selk: u32) -> PisaBatch {
    let bs = raw_bs.min(seq.div_ceil(2).max(1)).max(1);
    let q_blocks = seq.div_ceil(bs).max(1);
    let sel_k = raw_selk.min(q_blocks).max(1);
    let mut sel = vec![0u32; (q_blocks * sel_k) as usize];
    let mut cnt = Vec::with_capacity(q_blocks as usize);

    for qb in 0..q_blocks {
        let mut chosen: Vec<u32> = Vec::with_capacity(sel_k as usize);
        // Always include local causal block `qb` and global sink block `0`.
        chosen.push(qb);
        if qb > 0 && (chosen.len() as u32) < sel_k {
            chosen.push(0);
        }
        // Fill remaining slots with immediately preceding contiguous causal
        // blocks (static sink + trailing local window, no content routing).
        let mut b = qb;
        while b > 0 && (chosen.len() as u32) < sel_k {
            b -= 1;
            if !chosen.contains(&b) {
                chosen.push(b);
            }
        }
        chosen.sort_unstable();
        cnt.push(chosen.len() as u32);
        let row_off = (qb * sel_k) as usize;
        for (i, &blk) in chosen.iter().enumerate() {
            sel[row_off + i] = blk;
        }
    }

    let (rev_off, rev_q) = pisa_rev(&sel, &cnt, q_blocks, q_blocks, sel_k);

    PisaBatch {
        block_size: bs,
        sel_k,
        q_blocks,
        sel,
        cnt,
        rev_off,
        rev_q,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_offsets() {
        let (blocks, reduce) = blk_tables(2, 16, 4);
        assert_eq!(blocks, [0, 4, 8, 12]);
        assert_eq!(reduce, [0, 1, 2, 3, 16, 17, 18, 19]);
    }
}
