use super::ops::PISA_FANOUT;
use super::stream::gemm_quad;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::target::{CTRL_LEN, CTRL_PHASE};
use baux_ir::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf};
use baux_semantics::real::simd4::FloatQuad as f32x4;

/// Phase-gated cache overwrite delta `out = ctrl[CTRL_PHASE] * (new_v -
/// old_v)`: overwrites `(k_cache, v_cache)` via `ops::lbl_accum` when
/// `CTRL_PHASE == 1` (forward sweep) and leaves `(k_cache, v_cache)`
/// bit-identical when `CTRL_PHASE == 0` (reverse rematerialization).
#[must_use]
pub fn phase_diff() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let phase = Expr::load(2, Expr::ConstU32(CTRL_PHASE as u32));
    let delta = Expr::mul(phase, Expr::sub(Expr::mat(0), Expr::mat(1)));
    KernelSpec {
        name: "phase_diff",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("new_v", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("old_v", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("out", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, delta)],
        },
    }
}

const PISA_SUPER: usize = 4;

#[derive(Clone, Copy)]
pub(crate) struct QueryMeta {
    pub(crate) len: usize,
    pub(crate) mpos: usize,
    pub(crate) min_sc: f32,
    pub(crate) sum: f32,
    pub(crate) eval: usize,
}

impl QueryMeta {
    pub(super) const fn empty() -> Self {
        Self {
            len: 0,
            mpos: 0,
            min_sc: f32::NEG_INFINITY,
            sum: 0.0,
            eval: 0,
        }
    }
}

#[inline(always)]
fn clean_score(v: f32) -> f32 {
    if v.is_nan() { f32::NEG_INFINITY } else { v }
}

#[inline(always)]
pub(crate) fn better_cand(sa: f32, ia: u32, sb: f32, ib: u32) -> bool {
    sa > sb || (sa == sb && ia > ib)
}

#[inline(always)]
fn mask_tile(vals: [f32x4; 4], thresh: f32) -> u32 {
    let tv = f32x4::splat(thresh);
    let m0 = vals[0].simd_ge(tv).to_bitmask() as u32;
    let m1 = vals[1].simd_ge(tv).to_bitmask() as u32;
    let m2 = vals[2].simd_ge(tv).to_bitmask() as u32;
    let m3 = vals[3].simd_ge(tv).to_bitmask() as u32;
    m0 | (m1 << 4) | (m2 << 8) | (m3 << 12)
}

#[inline(always)]
fn push_sup(
    top: &mut [(f32, u32); PISA_SUPER],
    len: &mut usize,
    min_sc: &mut f32,
    min_pos: &mut usize,
    score: f32,
    idx: u32,
) {
    let sc = clean_score(score);
    let cur = *len;
    if cur < PISA_SUPER {
        top[cur] = (sc, idx);
        *len = cur + 1;
        if *len == PISA_SUPER {
            let mut w = 0usize;
            for i in 1..PISA_SUPER {
                if better_cand(top[w].0, top[w].1, top[i].0, top[i].1) {
                    w = i;
                }
            }
            *min_pos = w;
            *min_sc = top[w].0;
        }
        return;
    }
    let w = *min_pos;
    if !better_cand(sc, idx, top[w].0, top[w].1) {
        return;
    }
    top[w] = (sc, idx);
    let mut nw = 0usize;
    for i in 1..PISA_SUPER {
        if better_cand(top[nw].0, top[nw].1, top[i].0, top[i].1) {
            nw = i;
        }
    }
    *min_pos = nw;
    *min_sc = top[nw].0;
}

#[inline(always)]
fn push_top(row: &mut [(f32, u32)], meta: &mut QueryMeta, score: f32, idx: u32) {
    let cap = row.len();
    let sc = clean_score(score);
    if meta.len < cap {
        row[meta.len] = (sc, idx);
        meta.len += 1;
        if meta.len == cap {
            let mut w = 0usize;
            for i in 1..cap {
                if better_cand(row[w].0, row[w].1, row[i].0, row[i].1) {
                    w = i;
                }
            }
            meta.mpos = w;
            meta.min_sc = row[w].0;
        }
        return;
    }
    let w = meta.mpos;
    if !better_cand(sc, idx, row[w].0, row[w].1) {
        return;
    }
    row[w] = (sc, idx);
    let mut nw = 0usize;
    for i in 1..cap {
        if better_cand(row[nw].0, row[nw].1, row[i].0, row[i].1) {
            nw = i;
        }
    }
    meta.mpos = nw;
    meta.min_sc = row[nw].0;
}

/// Packs `m` contiguous `hd`-vectors into column-interleaved groups of 16
/// (`[ceil(m / 16) * hd]`, each entry `[[f32; 4]; 4]`, zero-padded tail).
pub(crate) fn pack_cols(rows: &[f32], m: usize, hd: usize, out: &mut Vec<[[f32; 4]; 4]>) {
    let ng = m.div_ceil(16);
    out.resize(ng * hd, [[0.0; 4]; 4]);
    for g in 0..ng {
        let base_r = g * 16;
        let valid = (m - base_r).min(16);
        let dst = &mut out[g * hd..(g + 1) * hd];
        if valid == 16 {
            for d in 0..hd {
                let mut cell = [[0.0f32; 4]; 4];
                for b in 0..4 {
                    let rb = base_r + b * 4;
                    cell[b] = [
                        rows[rb * hd + d],
                        rows[(rb + 1) * hd + d],
                        rows[(rb + 2) * hd + d],
                        rows[(rb + 3) * hd + d],
                    ];
                }
                dst[d] = cell;
            }
        } else {
            for d in 0..hd {
                let mut cell = [[0.0f32; 4]; 4];
                for c in 0..valid {
                    cell[c / 4][c % 4] = rows[(base_r + c) * hd + d];
                }
                dst[d] = cell;
            }
        }
    }
}

/// Zero-bounds-check 1-query x 16-column FMA tail microkernel.
#[inline(always)]
pub(crate) fn gemm_row(q0: &[f32], kp: &[[[f32; 4]; 4]]) -> [f32x4; 4] {
    let n = kp.len();
    let q0 = &q0[..n];
    let z = f32x4::splat(0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for d in 0..n {
        let s = f32x4::splat(q0[d]);
        a0 = s.mul_add(f32x4::from_array(kp[d][0]), a0);
        a1 = s.mul_add(f32x4::from_array(kp[d][1]), a1);
        a2 = s.mul_add(f32x4::from_array(kp[d][2]), a2);
        a3 = s.mul_add(f32x4::from_array(kp[d][3]), a3);
    }
    [a0, a1, a2, a3]
}

#[inline(always)]
pub(crate) fn push_tile(
    vals: [f32x4; 4],
    p_base: usize,
    lim: usize,
    row: &mut [(f32, u32)],
    meta: &mut QueryMeta,
    sum_v: &mut f32x4,
) {
    let cap = row.len();
    let valid_mask = if lim == 16 {
        *sum_v += (vals[0] + vals[1]) + (vals[2] + vals[3]);
        0xFFFFu32
    } else {
        let mut s = 0.0f32;
        for idx in 0..lim {
            let val = vals[idx >> 2].to_array()[idx & 3];
            if val.is_finite() {
                s += val;
            }
        }
        *sum_v += f32x4::from_array([s, 0.0, 0.0, 0.0]);
        (1u32 << lim) - 1
    };
    let mut m = if meta.len < cap {
        valid_mask
    } else {
        mask_tile(vals, meta.min_sc) & valid_mask
    };
    if m != 0 {
        let flat = [
            vals[0].to_array(),
            vals[1].to_array(),
            vals[2].to_array(),
            vals[3].to_array(),
        ];
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            let val = flat[bit >> 2][bit & 3];
            if meta.len < cap || val >= meta.min_sc {
                push_top(row, meta, val, (p_base + bit) as u32);
            }
        }
    }
}

#[inline(always)]
fn push_suptile(
    vals: [f32x4; 4],
    s_base: usize,
    lim: usize,
    top: &mut [(f32, u32); PISA_SUPER],
    len: &mut usize,
    min_sc: &mut f32,
    min_pos: &mut usize,
) {
    let valid_mask = if lim == 16 {
        0xFFFFu32
    } else {
        (1u32 << lim) - 1
    };
    let mut m = if *len < PISA_SUPER {
        valid_mask
    } else {
        mask_tile(vals, *min_sc) & valid_mask
    };
    if m != 0 {
        let flat = [
            vals[0].to_array(),
            vals[1].to_array(),
            vals[2].to_array(),
            vals[3].to_array(),
        ];
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            m &= m - 1;
            let val = flat[bit >> 2][bit & 3];
            if *len < PISA_SUPER || val >= *min_sc {
                push_sup(top, len, min_sc, min_pos, val, (s_base + bit) as u32);
            }
        }
    }
}

fn ext_queries(q_slice: &[f32], qb_n: usize, hd: usize) -> Vec<f32> {
    let hd2 = hd * 2;
    let mut q_ext = vec![0.0f32; qb_n * hd2];
    for qb in 0..qb_n {
        let src = &q_slice[qb * hd..(qb + 1) * hd];
        let dst = &mut q_ext[qb * hd2..(qb + 1) * hd2];
        dst[..hd].copy_from_slice(src);
        for d in 0..hd {
            dst[hd + d] = src[d].abs();
        }
    }
    q_ext
}

fn shard_l1(q_slice: &[f32], sup_p: &[[[f32; 4]; 4]], n_sup: usize, hd: usize) -> Vec<Vec<u32>> {
    let qb_n = q_slice.len() / hd;
    let hd2 = hd * 2;
    let ng_sup = n_sup.div_ceil(16);
    let q_ext = ext_queries(q_slice, qb_n, hd);
    let est_cap = (qb_n * PISA_SUPER / n_sup.max(1)).max(8);
    let mut buckets: Vec<Vec<u32>> = (0..n_sup).map(|_| Vec::with_capacity(est_cap)).collect();
    let mut l1_buf = vec![[f32x4::splat(0.0); 4]; 4 * ng_sup];
    let mut qb = 0usize;
    while qb + 4 <= qb_n {
        let (q0, q1, q2, q3) = (
            &q_ext[qb * hd2..(qb + 1) * hd2],
            &q_ext[(qb + 1) * hd2..(qb + 2) * hd2],
            &q_ext[(qb + 2) * hd2..(qb + 3) * hd2],
            &q_ext[(qb + 3) * hd2..(qb + 4) * hd2],
        );
        for g in 0..ng_sup {
            let sc = gemm_quad(q0, q1, q2, q3, &sup_p[g * hd2..(g + 1) * hd2]);
            for r in 0..4 {
                l1_buf[r * ng_sup + g] = sc[r];
            }
        }
        for r in 0..4 {
            let (mut st, mut sl, mut sm, mut sp) = (
                [(f32::NEG_INFINITY, 0u32); PISA_SUPER],
                0,
                f32::NEG_INFINITY,
                0,
            );
            for g in 0..ng_sup {
                push_suptile(
                    l1_buf[r * ng_sup + g],
                    g * 16,
                    (n_sup - g * 16).min(16),
                    &mut st,
                    &mut sl,
                    &mut sm,
                    &mut sp,
                );
            }
            for &(_, si) in &st[..sl] {
                buckets[si as usize].push((qb + r) as u32);
            }
        }
        qb += 4;
    }
    while qb < qb_n {
        let (mut st, mut sl, mut sm, mut sp) = (
            [(f32::NEG_INFINITY, 0u32); PISA_SUPER],
            0,
            f32::NEG_INFINITY,
            0,
        );
        let q0 = &q_ext[qb * hd2..(qb + 1) * hd2];
        for g in 0..ng_sup {
            let sc = gemm_row(q0, &sup_p[g * hd2..(g + 1) * hd2]);
            push_suptile(
                sc,
                g * 16,
                (n_sup - g * 16).min(16),
                &mut st,
                &mut sl,
                &mut sm,
                &mut sp,
            );
        }
        for &(_, si) in &st[..sl] {
            buckets[si as usize].push(qb as u32);
        }
        qb += 1;
    }
    buckets
}

/// Evaluates Level-1 Quest superblock pre-filter and Level-2 superblock-grouped
/// `4 x 16` FMA leaf scoring for a contiguous shard of query rows (100%
/// deterministic across 1-thread and multi-thread `std::thread::scope` runs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_shard(
    q_slice: &[f32],
    k_blk: &[f32],
    sup_p: &[[[f32; 4]; 4]],
    k_p: &[[[f32; 4]; 4]],
    n_sup: usize,
    past_total: usize,
    hd: usize,
    top_m: usize,
    q_top: &mut [(f32, u32)],
    meta: &mut [QueryMeta],
) {
    if q_slice.len() < hd {
        return;
    }
    let buckets = shard_l1(q_slice, sup_p, n_sup, hd);
    let fan = PISA_FANOUT as usize;
    let mut kp_local: Vec<[[f32; 4]; 4]> = Vec::new();
    let mut l2_buf = [[[f32x4::splat(0.0); 4]; 8]; 4];
    for (s, qlist) in buckets.iter().enumerate() {
        if qlist.is_empty() {
            continue;
        }
        let p0 = s * fan;
        let p1 = (p0 + fan).min(past_total);
        let ng = (p1 - p0).div_ceil(16);
        let kp_slice: &[[[f32; 4]; 4]] = if !k_p.is_empty() {
            let g0 = p0 / 16;
            &k_p[g0 * hd..(g0 + ng) * hd]
        } else {
            pack_cols(&k_blk[p0 * hd..p1 * hd], p1 - p0, hd, &mut kp_local);
            &kp_local[..ng * hd]
        };
        let mut qi = 0usize;
        while qi + 4 <= qlist.len() {
            let idxs = [
                qlist[qi] as usize,
                qlist[qi + 1] as usize,
                qlist[qi + 2] as usize,
                qlist[qi + 3] as usize,
            ];
            super::past::scan_quad(
                q_slice,
                idxs,
                kp_slice,
                p0,
                p1,
                hd,
                top_m,
                &mut l2_buf,
                q_top,
                meta,
            );
            qi += 4;
        }
        while qi < qlist.len() {
            super::past::scan_one(
                q_slice,
                qlist[qi] as usize,
                kp_slice,
                p0,
                p1,
                hd,
                top_m,
                q_top,
                meta,
            );
            qi += 1;
        }
    }
}
