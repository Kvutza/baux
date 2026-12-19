//! Tiled BLAS-accelerated slab pruning and refinement for
//! [`super::ExactBackend`].

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::baux::semantics::neighbor::simd::{simd_l2, simd_scaled};
use ndarray::ArrayView2;
use ndarray::linalg::general_mat_mul;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::scratch::{CHUNK_ROWS, ImLog};

const BATCH_TILE: usize = 64;

#[derive(Clone, Copy, Debug)]
pub(super) struct HeapEntry(pub(super) f64, pub(super) u64);

impl PartialEq for HeapEntry {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits() && self.1 == other.1
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .total_cmp(&other.0)
            .then_with(|| self.1.cmp(&other.1))
    }
}

#[inline(always)]
pub(super) fn row_dist2(a: &[f64], b: &[f64], x_scale: Option<&[f64]>) -> f64 {
    match x_scale {
        Some(sc) => simd_scaled(a, b, sc),
        None => simd_l2(a, b),
    }
}

#[inline(always)]
pub(super) fn push_heap(heap: &mut BinaryHeap<HeapEntry>, cap: usize, cand: HeapEntry) {
    if heap.len() < cap {
        heap.push(cand);
    } else if let Some(&worst) = heap.peek()
        && cand < worst
    {
        *heap.peek_mut().expect("non-empty heap") = cand;
    }
}

struct TilePlan<'a> {
    num_dim: usize,
    x_scale: Option<&'a [f64]>,
    inv_scale: Option<Vec<f32>>,
    inv_sq: Option<Vec<f32>>,
    slab_norms: Vec<[f32; CHUNK_ROWS]>,
    k_eff: usize,
    shortlist_k: usize,
}

struct TileScratch {
    a_buf: Vec<f32>,
    q_sq: Vec<f32>,
    dots: Vec<f32>,
    shortlists: Vec<BinaryHeap<HeapEntry>>,
    refine_heap: BinaryHeap<HeapEntry>,
}

impl TileScratch {
    fn new(d: usize, shortlist_k: usize, k_eff: usize) -> Self {
        Self {
            a_buf: vec![0.0_f32; BATCH_TILE * d],
            q_sq: vec![0.0_f32; BATCH_TILE],
            dots: vec![0.0_f32; BATCH_TILE * CHUNK_ROWS],
            shortlists: (0..BATCH_TILE)
                .map(|_| BinaryHeap::with_capacity(shortlist_k))
                .collect(),
            refine_heap: BinaryHeap::with_capacity(k_eff),
        }
    }
}

fn build_plan<'a>(
    rows: &ImLog,
    num_dim: usize,
    x_scale: Option<&'a [f64]>,
    k_eff: usize,
) -> TilePlan<'a> {
    let slabs = rows.sealed_slabs();
    #[cfg(not(target_arch = "wasm32"))]
    if slabs.len() >= 4 {
        slabs.par_iter().for_each(|s| {
            let _ = s.geometry();
        });
    }
    #[cfg(target_arch = "wasm32")]
    for s in slabs {
        let _ = s.geometry();
    }
    let inv_scale: Option<Vec<f32>> =
        x_scale.map(|sc| sc.iter().map(|&v| (1.0 / v) as f32).collect());
    let inv_sq: Option<Vec<f32>> =
        x_scale.map(|sc| sc.iter().map(|&v| (1.0 / (v * v)) as f32).collect());
    let slab_norms: Vec<[f32; CHUNK_ROWS]> = match inv_sq.as_deref() {
        Some(is2) => slabs
            .iter()
            .map(|s| {
                let mut out = [0.0_f32; CHUNK_ROWS];
                s.geometry().scaled_sq(is2, &mut out);
                out
            })
            .collect(),
        None => slabs.iter().map(|s| *s.geometry().row_sq()).collect(),
    };
    let shortlist_k = (k_eff + 16).min(rows.nrows());
    TilePlan {
        num_dim,
        x_scale,
        inv_scale,
        inv_sq,
        slab_norms,
        k_eff,
        shortlist_k,
    }
}

fn query_bounds(
    q_tile: &[f64],
    tile_len: usize,
    d: usize,
    shortlists: &mut [BinaryHeap<HeapEntry>],
) -> (Vec<f64>, Vec<f64>) {
    let mut q_lo = vec![f64::INFINITY; d];
    let mut q_hi = vec![f64::NEG_INFINITY; d];
    for b in 0..tile_len {
        shortlists[b].clear();
        let q_row = &q_tile[b * d..(b + 1) * d];
        for j in 0..d {
            let v = q_row[j];
            if v < q_lo[j] {
                q_lo[j] = v;
            }
            if v > q_hi[j] {
                q_hi[j] = v;
            }
        }
    }
    (q_lo, q_hi)
}

fn scan_tail(
    rows: &ImLog,
    q_tile: &[f64],
    tile_len: usize,
    plan: &TilePlan<'_>,
    shortlists: &mut [BinaryHeap<HeapEntry>],
) {
    let (tail_start, tail_slice, tail_nrows) = rows.tail_rows();
    if tail_nrows == 0 {
        return;
    }
    let d = plan.num_dim;
    for b in 0..tile_len {
        let q_row = &q_tile[b * d..(b + 1) * d];
        let heap = &mut shortlists[b];
        for (local_r, row) in tail_slice.chunks_exact(d).enumerate() {
            let dist2 = row_dist2(q_row, row, plan.x_scale);
            push_heap(
                heap,
                plan.shortlist_k,
                HeapEntry(dist2, (tail_start + local_r) as u64),
            );
        }
    }
}

fn tile_pruned(
    shortlists: &[BinaryHeap<HeapEntry>],
    tile_len: usize,
    shortlist_k: usize,
    box_lb: f64,
) -> bool {
    if box_lb <= 0.0 {
        return false;
    }
    let mut max_worst = 0.0_f64;
    for heap in shortlists.iter().take(tile_len) {
        if heap.len() < shortlist_k {
            return false;
        }
        if let Some(&w) = heap.peek() {
            if !w.0.is_finite() {
                return false;
            }
            if w.0 > max_worst {
                max_worst = w.0;
            }
        }
    }
    box_lb > max_worst * 1.0001 + 1e-9
}

fn center_tile(
    q_tile: &[f64],
    tile_len: usize,
    mean: &[f64],
    plan: &TilePlan<'_>,
    a_buf: &mut [f32],
    q_sq: &mut [f32],
) {
    let d = plan.num_dim;
    if let (Some(is), Some(is2)) = (plan.inv_scale.as_deref(), plan.inv_sq.as_deref()) {
        for b in 0..tile_len {
            let q_row = &q_tile[b * d..(b + 1) * d];
            let a_row = &mut a_buf[b * d..(b + 1) * d];
            let mut sq = 0.0_f32;
            for j in 0..d {
                let diff = (q_row[j] - mean[j]) as f32;
                let qs = diff * is[j];
                sq = qs.mul_add(qs, sq);
                a_row[j] = diff * is2[j];
            }
            q_sq[b] = sq;
        }
    } else {
        for b in 0..tile_len {
            let q_row = &q_tile[b * d..(b + 1) * d];
            let a_row = &mut a_buf[b * d..(b + 1) * d];
            let mut sq = 0.0_f32;
            for j in 0..d {
                let diff = (q_row[j] - mean[j]) as f32;
                sq = diff.mul_add(diff, sq);
                a_row[j] = diff;
            }
            q_sq[b] = sq;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn score_slab(
    rows: &ImLog,
    q_tile: &[f64],
    plan: &TilePlan<'_>,
    tile_len: usize,
    shortlist_k: usize,
    box_lb: f64,
    start_r: u64,
    norms: &[f32; CHUNK_ROWS],
    scratch: &mut TileScratch,
) {
    let d = plan.num_dim;
    for b in 0..tile_len {
        let heap = &mut scratch.shortlists[b];
        if box_lb > 0.0
            && heap.len() == shortlist_k
            && let Some(&w) = heap.peek()
            && w.0.is_finite()
            && box_lb > w.0 * 1.0001 + 1e-9
        {
            continue;
        }
        let q2 = scratch.q_sq[b];
        let d_row = &scratch.dots[b * CHUNK_ROWS..(b + 1) * CHUNK_ROWS];
        let q_row = &q_tile[b * d..(b + 1) * d];
        let mut worst = if heap.len() == shortlist_k {
            heap.peek().map_or(f64::INFINITY, |e| e.0)
        } else {
            f64::INFINITY
        };
        for r in 0..CHUNK_ROWS {
            let raw = q2 + norms[r] + d_row[r];
            let est = if raw.is_finite() {
                f64::from(raw.max(0.0))
            } else {
                row_dist2(q_row, rows.row_slice(start_r as usize + r), plan.x_scale)
            };
            if est < worst || heap.len() < shortlist_k {
                push_heap(heap, shortlist_k, HeapEntry(est, start_r + r as u64));
                if heap.len() == shortlist_k {
                    worst = heap.peek().map_or(f64::INFINITY, |e| e.0);
                }
            }
        }
    }
}

fn refine_tile(
    rows: &ImLog,
    q_tile: &[f64],
    tile_len: usize,
    plan: &TilePlan<'_>,
    scratch: &mut TileScratch,
    out_dist: &mut [f64],
    out_idx: &mut [i64],
) {
    let d = plan.num_dim;
    let k_eff = plan.k_eff;
    for b in 0..tile_len {
        let q_row = &q_tile[b * d..(b + 1) * d];
        scratch.refine_heap.clear();
        for entry in scratch.shortlists[b].iter() {
            let idx = entry.1 as usize;
            let exact = row_dist2(q_row, rows.row_slice(idx), plan.x_scale);
            push_heap(&mut scratch.refine_heap, k_eff, HeapEntry(exact, entry.1));
        }
        let sorted = std::mem::take(&mut scratch.refine_heap).into_sorted_vec();
        let d_out = &mut out_dist[b * k_eff..(b + 1) * k_eff];
        let i_out = &mut out_idx[b * k_eff..(b + 1) * k_eff];
        for (ki, ent) in sorted.iter().enumerate() {
            d_out[ki] = ent.0;
            i_out[ki] = ent.1 as i64;
        }
        scratch
            .refine_heap
            .reserve(k_eff.saturating_sub(scratch.refine_heap.capacity()));
    }
}

fn search_tile(
    rows: &ImLog,
    q_tile: &[f64],
    tile_len: usize,
    plan: &TilePlan<'_>,
    scratch: &mut TileScratch,
    out_dist: &mut [f64],
    out_idx: &mut [i64],
) {
    let d = plan.num_dim;
    let (q_lo, q_hi) = query_bounds(q_tile, tile_len, d, &mut scratch.shortlists);
    scan_tail(rows, q_tile, tile_len, plan, &mut scratch.shortlists);

    let slabs = rows.sealed_slabs();
    let mut order: Vec<(usize, f64)> = slabs
        .iter()
        .enumerate()
        .map(|(s_idx, slab)| (s_idx, slab.geometry().box_dist2(&q_lo, &q_hi, plan.x_scale)))
        .collect();
    order.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

    for &(s_idx, box_lb) in &order {
        if tile_pruned(&scratch.shortlists, tile_len, plan.shortlist_k, box_lb) {
            break;
        }
        let geom = slabs[s_idx].geometry();
        center_tile(
            q_tile,
            tile_len,
            geom.mean(),
            plan,
            &mut scratch.a_buf,
            &mut scratch.q_sq,
        );
        let a_view = ArrayView2::from_shape((tile_len, d), &scratch.a_buf[..tile_len * d])
            .expect("a_view shape");
        let mut dots_view = ndarray::ArrayViewMut2::from_shape(
            (tile_len, CHUNK_ROWS),
            &mut scratch.dots[..tile_len * CHUNK_ROWS],
        )
        .expect("dots_view shape");
        general_mat_mul(
            -2.0_f32,
            &a_view,
            &geom.cols_view(),
            0.0_f32,
            &mut dots_view,
        );
        score_slab(
            rows,
            q_tile,
            plan,
            tile_len,
            plan.shortlist_k,
            box_lb,
            (s_idx * CHUNK_ROWS) as u64,
            &plan.slab_norms[s_idx],
            scratch,
        );
    }

    refine_tile(rows, q_tile, tile_len, plan, scratch, out_dist, out_idx);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn search_tiled(
    rows: &ImLog,
    num_dim: usize,
    q_slice: &[f64],
    n_query: usize,
    x_scale: Option<&[f64]>,
    k_eff: usize,
    flat_dist: &mut [f64],
    flat_idx: &mut [i64],
) {
    let plan = build_plan(rows, num_dim, x_scale, k_eff);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = n_query;
        flat_dist
            .par_chunks_mut(BATCH_TILE * k_eff)
            .zip(flat_idx.par_chunks_mut(BATCH_TILE * k_eff))
            .enumerate()
            .for_each_init(
                || TileScratch::new(num_dim, plan.shortlist_k, k_eff),
                |scratch, (tile_i, (d_out, i_out))| {
                    let start_q = tile_i * BATCH_TILE;
                    let tile_len = d_out.len() / k_eff;
                    let q_tile = &q_slice[start_q * num_dim..(start_q + tile_len) * num_dim];
                    search_tile(rows, q_tile, tile_len, &plan, scratch, d_out, i_out);
                },
            );
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut scratch = TileScratch::new(num_dim, plan.shortlist_k, k_eff);
        let mut start_q = 0;
        while start_q < n_query {
            let tile_len = (n_query - start_q).min(BATCH_TILE);
            let q_tile = &q_slice[start_q * num_dim..(start_q + tile_len) * num_dim];
            let d_out = &mut flat_dist[start_q * k_eff..(start_q + tile_len) * k_eff];
            let i_out = &mut flat_idx[start_q * k_eff..(start_q + tile_len) * k_eff];
            search_tile(rows, q_tile, tile_len, &plan, &mut scratch, d_out, i_out);
            start_q += tile_len;
        }
    }
}
