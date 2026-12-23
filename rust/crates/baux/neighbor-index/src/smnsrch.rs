//! In-RAM exhaustive search for small/mid observation counts (N ≤ 8192).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::neighbor_index::distance::{bpann_f32, l2_f32};
use crate::neighbor_index::parallel::use_rayon;
use ndarray::ArrayView2;
use rayon::prelude::*;

/// When `len() ≤` this, search uses a resident flat f32 matrix + heap top-k.
/// Covers turbo-enn mid checkpoints and the post-4096 pending window before
/// the indexed path becomes preferable.
pub const N_LIMIT: usize = 8192;

/// Total order wrapper so squared distances can live in a binary heap.
#[derive(Copy, Clone, Debug)]
pub struct OrderedF32(pub f32);

impl PartialEq for OrderedF32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}
impl Eq for OrderedF32 {}
impl PartialOrd for OrderedF32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrderedF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Inputs, reusable scratch buffers, and outputs for one flat-matrix top-k
/// ranking call. The buffers remain caller-owned so query loops can reuse them.
pub struct RankL2Args<'a> {
    pub flat: &'a [f32],
    pub n: usize,
    pub d: usize,
    pub k_eff: usize,
    pub pool_k: usize,
    pub exclude_nearest: bool,
    pub heap: &'a mut BinaryHeap<(OrderedF32, u32)>,
    pub scratch: &'a mut Vec<(OrderedF32, u32)>,
    pub out_dist: &'a mut [f64],
    pub out_idx: &'a mut [i64],
}

/// k-smallest squared-L2 neighbors against a flat `N·D` f32 matrix written
/// directly into provided output slices without dynamic allocation.
pub fn rank_l2(query: &[f32], args: RankL2Args<'_>) {
    let RankL2Args {
        flat,
        n,
        d,
        k_eff,
        pool_k,
        exclude_nearest,
        heap,
        scratch,
        out_dist,
        out_idx,
    } = args;
    if k_eff == 0 || n == 0 {
        return;
    }
    let target_k = pool_k.min(n);
    heap.clear();
    for i in 0..n {
        let row = &flat[i * d..(i + 1) * d];
        let dist = l2_f32(query, row);
        let id = i as u32;
        if heap.len() < target_k {
            heap.push((OrderedF32(dist), id));
        } else if let Some(&(OrderedF32(worst), _)) = heap.peek()
            && dist < worst
        {
            heap.pop();
            heap.push((OrderedF32(dist), id));
        }
    }
    scratch.clear();
    scratch.extend(heap.drain());
    scratch.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let start = if exclude_nearest && scratch.len() > 1 {
        1
    } else {
        0
    };
    let take = k_eff.min(scratch.len().saturating_sub(start));
    for (j, item) in scratch[start..start + take].iter().enumerate() {
        out_dist[j] = item.0.0 as f64;
        out_idx[j] = item.1 as i64;
    }
}

/// k-smallest squared-L2 neighbors against a flat `N·D` f32 matrix (max-heap of
/// size k).
pub fn topk_l2(query: &[f32], flat: &[f32], n: usize, d: usize, k: usize) -> Vec<(u32, f32)> {
    assert_eq!(query.len(), d);
    assert_eq!(flat.len(), n * d);
    if k == 0 || n == 0 {
        return Vec::new();
    }
    let k = k.min(n);
    let mut heap: BinaryHeap<(OrderedF32, u32)> = BinaryHeap::with_capacity(k);
    for i in 0..n {
        let row = &flat[i * d..(i + 1) * d];
        let dist = l2_f32(query, row);
        let id = i as u32;
        if heap.len() < k {
            heap.push((OrderedF32(dist), id));
        } else if let Some(&(OrderedF32(worst), _)) = heap.peek()
            && dist < worst
        {
            heap.pop();
            heap.push((OrderedF32(dist), id));
        }
    }
    let mut out: Vec<(u32, f32)> = heap
        .into_iter()
        .map(|(OrderedF32(d), id)| (id, d))
        .collect();
    out.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    out
}

/// Score queries in parallel directly into pre-allocated `dist2s` and `indices`
/// slices with zero per-query heap allocations.
pub fn score_flat(
    queries: &ArrayView2<f64>,
    args: &ScoreQueriesFlat<'_>,
    dist2s: &mut [f64],
    indices: &mut [i64],
) {
    let ScoreQueriesFlat {
        flat,
        total,
        num_dim,
        scale_x,
        x_scale,
        k_eff,
        pool_k,
        exclude_nearest,
    } = *args;
    let n_query = queries.nrows();
    if n_query == 0 || k_eff == 0 {
        return;
    }

    if use_rayon() && n_query > 1 {
        dist2s
            .par_chunks_exact_mut(k_eff)
            .zip(indices.par_chunks_exact_mut(k_eff))
            .enumerate()
            .for_each_init(
                || {
                    (
                        BinaryHeap::with_capacity(pool_k + 1),
                        Vec::with_capacity(pool_k + 1),
                        Vec::with_capacity(num_dim),
                    )
                },
                |(heap, scratch, q_f32), (q, (dist_row, idx_row))| {
                    let q_row = queries.row(q);
                    q_f32.clear();
                    if scale_x {
                        q_f32.extend(
                            q_row
                                .iter()
                                .zip(x_scale.iter())
                                .map(|(&v, &s)| (v / s) as f32),
                        );
                    } else {
                        q_f32.extend(q_row.iter().map(|&v| v as f32));
                    }
                    rank_l2(
                        q_f32,
                        RankL2Args {
                            flat,
                            n: total,
                            d: num_dim,
                            k_eff,
                            pool_k,
                            exclude_nearest,
                            heap,
                            scratch,
                            out_dist: dist_row,
                            out_idx: idx_row,
                        },
                    );
                },
            );
    } else {
        let mut heap = BinaryHeap::with_capacity(pool_k + 1);
        let mut scratch = Vec::with_capacity(pool_k + 1);
        let mut q_f32 = Vec::with_capacity(num_dim);
        for q in 0..n_query {
            let dist_row = &mut dist2s[q * k_eff..(q + 1) * k_eff];
            let idx_row = &mut indices[q * k_eff..(q + 1) * k_eff];
            let q_row = queries.row(q);
            q_f32.clear();
            if scale_x {
                q_f32.extend(
                    q_row
                        .iter()
                        .zip(x_scale.iter())
                        .map(|(&v, &s)| (v / s) as f32),
                );
            } else {
                q_f32.extend(q_row.iter().map(|&v| v as f32));
            }
            rank_l2(
                &q_f32,
                RankL2Args {
                    flat,
                    n: total,
                    d: num_dim,
                    k_eff,
                    pool_k,
                    exclude_nearest,
                    heap: &mut heap,
                    scratch: &mut scratch,
                    out_dist: dist_row,
                    out_idx: idx_row,
                },
            );
        }
    }
}

/// Parameters for [`score_queries`].
pub struct ScoreQueriesFlat<'a> {
    pub flat: &'a [f32],
    pub total: usize,
    pub num_dim: usize,
    pub scale_x: bool,
    pub x_scale: &'a [f64],
    pub k_eff: usize,
    pub pool_k: usize,
    pub exclude_nearest: bool,
}

/// Score every query against a flat train matrix; return per-query (dists,
/// ids).
pub fn score_queries(
    query_rows: &[Vec<f64>],
    args: &ScoreQueriesFlat<'_>,
) -> Vec<(Vec<f64>, Vec<i64>)> {
    let ScoreQueriesFlat {
        flat,
        total,
        num_dim,
        scale_x,
        x_scale,
        k_eff,
        pool_k,
        exclude_nearest,
    } = *args;
    let n_query = query_rows.len();
    if n_query == 0 || k_eff == 0 {
        return Vec::new();
    }
    let mut dist2s = vec![0.0; n_query * k_eff];
    let mut indices = vec![0i64; n_query * k_eff];

    let score_one = |(q, (dist_row, idx_row)): (usize, (&mut [f64], &mut [i64]))| {
        let mut heap = BinaryHeap::with_capacity(pool_k + 1);
        let mut scratch = Vec::with_capacity(pool_k + 1);
        let mut q_f32 = Vec::with_capacity(num_dim);
        let q_row = &query_rows[q];
        if scale_x {
            q_f32.extend(
                q_row
                    .iter()
                    .zip(x_scale.iter())
                    .map(|(&v, &s)| (v / s) as f32),
            );
        } else {
            q_f32.extend(q_row.iter().map(|&v| v as f32));
        }
        rank_l2(
            &q_f32,
            RankL2Args {
                flat,
                n: total,
                d: num_dim,
                k_eff,
                pool_k,
                exclude_nearest,
                heap: &mut heap,
                scratch: &mut scratch,
                out_dist: dist_row,
                out_idx: idx_row,
            },
        );
    };

    if use_rayon() && n_query > 1 {
        dist2s
            .par_chunks_exact_mut(k_eff)
            .zip(indices.par_chunks_exact_mut(k_eff))
            .enumerate()
            .for_each(score_one);
    } else {
        dist2s
            .chunks_exact_mut(k_eff)
            .zip(indices.chunks_exact_mut(k_eff))
            .enumerate()
            .for_each(score_one);
    }

    (0..n_query)
        .map(|q| {
            (
                dist2s[q * k_eff..(q + 1) * k_eff].to_vec(),
                indices[q * k_eff..(q + 1) * k_eff].to_vec(),
            )
        })
        .collect()
}

/// Load or build the resident flat f32 train cache for small-N search.
pub fn load_cache(
    cached: Option<&(usize, std::sync::Arc<[f32]>)>,
    train_x: &crate::neighbor_index::mmap_store::MmapColumnStore,
    num_dim: usize,
    scale_x: bool,
    x_scale: &[f64],
    n: usize,
) -> Result<std::sync::Arc<[f32]>, crate::neighbor_index::error::BpannError> {
    assert!(n <= N_LIMIT);
    if let Some((cached_n, data)) = cached
        && *cached_n == n
        && data.len() == n * num_dim
    {
        return Ok(std::sync::Arc::clone(data));
    }
    let mut flat = Vec::with_capacity(n * num_dim);
    let mut buf = Vec::with_capacity(num_dim);
    for i in 0..n {
        let row = train_x.row_slice(i)?;
        bpann_f32(row, scale_x, x_scale, &mut buf);
        flat.extend_from_slice(&buf);
    }
    Ok(std::sync::Arc::from(flat.into_boxed_slice()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_001() {
        assert_eq!(N_LIMIT, 8192);
    }

    #[test]
    fn test_002() {
        assert!(topk_l2(&[0.0], &[], 0, 1, 1).is_empty());
        let flat = [0.0f32, 1.0, 2.0];
        let hits = topk_l2(&[0.0], &flat, 3, 1, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 0);
        assert_eq!(hits[1].0, 1);
        assert!(OrderedF32(1.0) > OrderedF32(0.0));
    }

    #[test]
    fn test_003() {
        // rows: (0,0), (3,0), (1,0) — nearest to (0,0) is id 0 then 2
        let flat = [0.0f32, 0.0, 3.0, 0.0, 1.0, 0.0];
        let hits = topk_l2(&[0.0, 0.0], &flat, 3, 2, 2);
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![0, 2]);
        assert!((hits[0].1 - 0.0).abs() < 1e-6);
        assert!((hits[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_004() {
        let flat = [0.0f32, 0.0, 1.0, 0.0, 4.0, 0.0];
        let out = score_queries(
            &[vec![0.0, 0.0]],
            &ScoreQueriesFlat {
                flat: &flat,
                total: 3,
                num_dim: 2,
                scale_x: false,
                x_scale: &[1.0, 1.0],
                k_eff: 1,
                pool_k: 2,
                exclude_nearest: true,
            },
        );
        assert_eq!(out[0].1[0], 1);
    }

    #[test]
    fn ordered_f32() {
        assert_eq!(OrderedF32(f32::NAN), OrderedF32(f32::NAN));
        assert_eq!(
            OrderedF32(f32::NAN).cmp(&OrderedF32(f32::NAN)),
            Ordering::Equal
        );
        assert!(OrderedF32(-0.0) < OrderedF32(0.0));
        let mut heap = BinaryHeap::new();
        heap.push(OrderedF32(1.0));
        heap.push(OrderedF32(f32::NAN));
        heap.push(OrderedF32(-2.0));
        assert!(heap.pop().unwrap().0.is_nan());
        assert_eq!(heap.pop().unwrap(), OrderedF32(1.0));
        assert_eq!(heap.pop().unwrap(), OrderedF32(-2.0));
    }
}
