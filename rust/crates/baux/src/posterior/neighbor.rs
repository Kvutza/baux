//! Neighbor lookup helpers for posterior computation.

use baux::semantics::neighbor::{
    DistanceMetric, PoolBound, certify_topk, is_certified, refine_bound,
};
use ndarray::{Array2, Array3, ArrayView2, Axis};

use crate::draw::{DrawInternals, NeighborData};
use crate::error::ENNError;
use crate::index::IndexDriver;
use crate::model::ENN;
use crate::params::{ENNParams, PosteriorFlags};

use super::neighbor_dist::{metric_row, row_query, squared_l2, train_scales};
use super::tie_break::{FaissPoolFinalizeCtx, PoolTieScratch, finalize_topk, topk_dists};

#[derive(Debug, Clone)]
pub struct Pool {
    pub idx: Array2<i64>,
    pub dist2_f32: Array2<f64>,
    pub search_k: usize,
    pub exclude_nearest: bool,
}

#[derive(Debug, Clone)]
pub struct TopK {
    dist2s: Array2<f64>,
    idx: Array2<i64>,
}

impl TopK {
    pub fn dist2s(&self) -> &Array2<f64> {
        &self.dist2s
    }

    pub fn idx(&self) -> &Array2<i64> {
        &self.idx
    }

    pub fn into_parts(self) -> (Array2<f64>, Array2<i64>) {
        (self.dist2s, self.idx)
    }
}

impl Pool {
    pub fn search(
        model: &ENN,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<Self, ENNError> {
        let sk = search_k.max(0) as usize;
        let pool_k = (sk + 8).min(model.num_obs());
        let (dist2_f32, idx) = if sk == 0 || pool_k == 0 {
            (
                Array2::from_elem((x.nrows(), 0), f64::INFINITY),
                Array2::from_elem((x.nrows(), 0), -1i64),
            )
        } else {
            model.backend_search(x, pool_k as i32, exclude_nearest)?
        };
        Ok(Self {
            idx,
            dist2_f32,
            search_k: sk,
            exclude_nearest,
        })
    }

    pub fn row_bound(&self, row: usize, num_obs: usize) -> PoolBound {
        let b32 = if self.idx.ncols() + usize::from(self.exclude_nearest) >= num_obs {
            f64::INFINITY
        } else {
            self.dist2_f32
                .row(row)
                .iter()
                .zip(self.idx.row(row).iter())
                .filter_map(|(&d2, &id)| (id >= 0 && d2.is_finite()).then_some(d2))
                .reduce(f64::max)
                .map_or(0.0, |d2| d2.max(0.0).sqrt())
        };
        PoolBound {
            b32,
            eps_scale: 1e-6 * b32.max(1.0),
        }
    }

    pub fn certify(
        self,
        model: &ENN,
        x: &ArrayView2<f64>,
        tie_neighbors: bool,
    ) -> Result<TopK, ENNError> {
        let (n_query, n_train, skip) = (
            x.nrows(),
            model.num_obs(),
            usize::from(self.exclude_nearest),
        );
        let out_cols = self.search_k.saturating_sub(skip);
        let k = out_cols.min(n_train.saturating_sub(skip));
        let mut dist2s = Array2::from_elem((n_query, out_cols), f64::INFINITY);
        let mut idx = Array2::from_elem((n_query, out_cols), -1i64);
        if k == 0 {
            return Ok(TopK { dist2s, idx });
        }
        let pool_k = self.idx.ncols() + skip;
        let metric = model.geometry();
        let scales = train_scales(model, metric)?;
        let dist2_f64 = if scales.is_some() || tie_neighbors {
            dist2s_indices(model, x, &self.idx)
        } else {
            self.dist2_f32.clone()
        };
        let mut pairs = Vec::with_capacity(self.idx.ncols());
        for i in 0..n_query {
            row_pairs(&dist2_f64, &self.idx, i, &mut pairs);
            let bound = self.row_bound(i, n_train);
            let tie = tie_neighbors
                && pool_k < n_train
                && pairs.len() >= k
                && pairs
                    .last()
                    .is_some_and(|l| pairs[k - 1].0.total_cmp(&l.0).is_eq());
            let top = if let Some((ref sc, local_k, s_min, s_max)) = scales {
                metric_row(
                    model,
                    x.row(i),
                    &pairs,
                    (k, skip, bound, tie),
                    (metric, sc, local_k, s_min, s_max),
                )
            } else {
                (!tie)
                    .then(|| certify_topk(&pairs, k, bound))
                    .flatten()
                    .filter(|t| {
                        t.last().is_none_or(|&(d, _)| {
                            is_certified(d, bound) && d <= refine_bound(bound)
                        })
                    })
                    .unwrap_or_else(|| {
                        if model.x_opt().is_some() || tie_neighbors {
                            let d = row_query(model, x.row(i));
                            topk_dists(&d, (k + skip).min(n_train), true)
                                .into_iter()
                                .skip(skip)
                                .take(k)
                                .map(|t| (d[t], t as i64))
                                .collect()
                        } else {
                            pairs.iter().copied().take(k).collect()
                        }
                    })
            };
            for (j, (d, t)) in top.into_iter().enumerate() {
                dist2s[[i, j]] = d;
                idx[[i, j]] = t;
            }
        }
        Ok(TopK { dist2s, idx })
    }
}

pub(crate) fn index_search(
    model: &ENN,
    x: &ArrayView2<f64>,
    search_k: i32,
    exclude_nearest: bool,
    tie_neighbors: bool,
) -> Result<(Array2<f64>, Array2<i64>), ENNError> {
    if search_k < 0 {
        return Err(ENNError::InvalidParameter(format!(
            "search_k must be non-negative, got {search_k}"
        )));
    }
    if model.backend_driver() == IndexDriver::Exact && model.geometry() == DistanceMetric::Euclidean
    {
        f64_topk(model, x, search_k, exclude_nearest, tie_neighbors)
    } else {
        let pool = Pool::search(model, x, search_k, exclude_nearest)?;
        Ok(pool.certify(model, x, tie_neighbors)?.into_parts())
    }
}

pub fn empty_internals(model: &ENN, batch_size: usize) -> DrawInternals {
    DrawInternals::new(
        vec![vec![]; batch_size],
        Array3::zeros((batch_size, 0, model.num_metrics())),
        Array2::ones((batch_size, model.num_metrics())),
        Array2::zeros((batch_size, model.num_metrics())),
        Array2::ones((batch_size, model.num_metrics())),
        Array2::ones((batch_size, model.num_metrics())),
        Array2::zeros((batch_size, model.num_metrics())),
    )
}

pub(crate) fn dist2s_indices(model: &ENN, x: &ArrayView2<f64>, idx: &Array2<i64>) -> Array2<f64> {
    let (n_query, k) = (idx.nrows(), idx.ncols());
    if let Some(train_x) = model.x_opt() {
        return Array2::from_shape_fn((n_query, k), |(i, j)| {
            let ni = idx[[i, j]];
            if ni < 0 {
                f64::INFINITY
            } else {
                squared_l2(
                    x.row(i),
                    train_x.row(ni as usize),
                    model.scale_x,
                    model.x_scale.view(),
                )
            }
        });
    }
    let mut unique: Vec<usize> = idx
        .iter()
        .filter_map(|&ni| (ni >= 0).then_some(ni as usize))
        .collect();
    unique.sort_unstable();
    unique.dedup();
    let mut row_map = std::collections::HashMap::with_capacity(unique.len());
    if !unique.is_empty() {
        let (train_x, _, _) = model
            .rows()
            .train_rows(&unique)
            .expect("train_rows for neighbors");
        for (pos, &u) in unique.iter().enumerate() {
            row_map.insert(u, train_x.row(pos).to_owned());
        }
    }
    Array2::from_shape_fn((n_query, k), |(i, j)| {
        let ni = idx[[i, j]];
        if ni < 0 {
            f64::INFINITY
        } else {
            let t_row = row_map.get(&(ni as usize)).expect("neighbor row").view();
            squared_l2(x.row(i), t_row, model.scale_x, model.x_scale.view())
        }
    })
}

fn row_pairs(dist2s: &Array2<f64>, idx: &Array2<i64>, row: usize, out: &mut Vec<(f64, i64)>) {
    out.clear();
    out.extend(
        dist2s
            .row(row)
            .iter()
            .zip(idx.row(row).iter())
            .filter_map(|(&d, &t)| (t >= 0).then_some((d, t))),
    );
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
}

#[cfg(test)]
fn faiss_row(dist2s_faiss: &Array2<f64>, idx_faiss: &Array2<i64>, row: usize) -> Vec<(f64, i64)> {
    let mut pairs = Vec::with_capacity(idx_faiss.ncols());
    row_pairs(dist2s_faiss, idx_faiss, row, &mut pairs);
    pairs
}

pub(crate) fn f64_topk(
    model: &ENN,
    x: &ArrayView2<f64>,
    search_k: i32,
    exclude_nearest: bool,
    tie_neighbors: bool,
) -> Result<(Array2<f64>, Array2<i64>), ENNError> {
    if search_k < 0 {
        return Err(ENNError::InvalidParameter(format!(
            "search_k must be non-negative, got {search_k}"
        )));
    }
    let n_query = x.nrows();
    let n_train = model.num_obs();
    let search_k = search_k as usize;
    let k = search_k.min(n_train);
    if k == 0 {
        return Ok(apply_nearest(
            Array2::from_elem((n_query, search_k), f64::INFINITY),
            Array2::from_elem((n_query, search_k), -1i64),
            exclude_nearest,
        ));
    }
    let mut dist2s = Array2::from_elem((n_query, search_k), f64::INFINITY);
    let mut idx = Array2::from_elem((n_query, search_k), -1i64);
    let faiss_search_k = if tie_neighbors && k < n_train {
        search_k.max(k + 1).min(n_train)
    } else {
        search_k
    };

    let (dist2s_search, idx_faiss) = model.backend_search(x, faiss_search_k as i32, false)?;
    let dist2s_faiss = if tie_neighbors {
        dist2s_indices(model, x, &idx_faiss)
    } else {
        dist2s_search
    };

    let mut tie_scratch: PoolTieScratch = (Vec::new(), Vec::new());
    let mut pairs = Vec::with_capacity(faiss_search_k);
    for i in 0..n_query {
        row_pairs(&dist2s_faiss, &idx_faiss, i, &mut pairs);
        let mut ctx = FaissPoolFinalizeCtx {
            precomputed_row_dists: None,
            faiss_pool_size: faiss_search_k,
            tie_scratch: &mut tie_scratch,
        };
        if finalize_topk(model, x.row(i), &mut pairs, k, tie_neighbors, &mut ctx) {
            let row_dists_vec = row_query(model, x.row(i));
            let best = topk_dists(&row_dists_vec, k, true);
            for (j, &t) in best.iter().enumerate() {
                dist2s[[i, j]] = row_dists_vec[t];
                idx[[i, j]] = t as i64;
            }
            continue;
        }
        for (j, &(d, t)) in pairs.iter().enumerate() {
            dist2s[[i, j]] = d;
            idx[[i, j]] = t;
        }
    }
    Ok(apply_nearest(dist2s, idx, exclude_nearest))
}

fn apply_nearest(
    dist2s: Array2<f64>,
    idx: Array2<i64>,
    exclude_nearest: bool,
) -> (Array2<f64>, Array2<i64>) {
    if !exclude_nearest {
        return (dist2s, idx);
    }
    let n_query = dist2s.nrows();
    let nc = dist2s.ncols();
    if nc <= 1 {
        (
            Array2::zeros((n_query, nc.saturating_sub(1))),
            Array2::zeros((n_query, nc.saturating_sub(1))),
        )
    } else {
        (
            dist2s
                .slice_axis(Axis(1), ndarray::Slice::from(1..))
                .to_owned(),
            idx.slice_axis(Axis(1), ndarray::Slice::from(1..))
                .to_owned(),
        )
    }
}

pub(crate) fn get_data(
    model: &ENN,
    x: &ArrayView2<f64>,
    params: &ENNParams,
    exclude_nearest: bool,
    tie_neighbors: bool,
) -> Result<Option<NeighborData>, ENNError> {
    if exclude_nearest && model.num_obs() <= 1 {
        return Err(ENNError::InvalidParameter(format!(
            "exclude_nearest=True requires at least 2 observations, got {}",
            model.num_obs()
        )));
    }
    let search_k = if exclude_nearest {
        (params.k_neighbors as usize + 1).min(model.num_obs())
    } else {
        (params.k_neighbors as usize).min(model.num_obs())
    };

    if search_k == 0 {
        return Ok(None);
    }

    let (dist2s_full, idx_full) =
        index_search(model, x, search_k as i32, exclude_nearest, tie_neighbors)?;

    let available_k = if exclude_nearest {
        search_k.saturating_sub(1)
    } else {
        search_k
    };
    let k = (params.k_neighbors as usize).min(available_k);

    if k == 0 {
        return Ok(None);
    }

    let dist2s = dist2s_full
        .slice_axis(Axis(1), ndarray::Slice::from(..k))
        .to_owned();
    let idx: Vec<Vec<usize>> = idx_full
        .slice_axis(Axis(1), ndarray::Slice::from(..k))
        .rows()
        .into_iter()
        .map(|row| row.iter().map(|&i| i as usize).collect())
        .collect();

    let n_query = x.nrows();
    let num_metrics = model.num_metrics();
    let mut y_neighbors = Array2::zeros((n_query * k, num_metrics));

    for (i, idx_row) in idx.iter().enumerate().take(n_query) {
        let base_idx = i * k;
        for (j, &neighbor_idx) in idx_row.iter().enumerate() {
            let source_row = model.rows().row_y(neighbor_idx).expect("row_y");
            y_neighbors.row_mut(base_idx + j).assign(&source_row.view());
        }
    }
    Ok(Some(NeighborData::new(dist2s, idx, y_neighbors, k)))
}

fn conditional_ready(
    dist2_train: &Array2<f64>,
    dist2_whatif: &Array2<f64>,
    batch_size: usize,
    n_candidates: usize,
) -> Result<Option<()>, ENNError> {
    if n_candidates == 0 || batch_size == 0 {
        return Ok(None);
    }
    if dist2_train.iter().any(|v| !v.is_finite()) || dist2_whatif.iter().any(|v| !v.is_finite()) {
        return Err(ENNError::InvalidParameter(
            "NaN or Inf in distance computation (check x, x_whatif for invalid values)".to_string(),
        ));
    }
    Ok(Some(()))
}

pub(crate) fn conditional_data(
    model: &ENN,
    x: &ArrayView2<f64>,
    x_whatif: &ArrayView2<f64>,
    y_whatif: &ArrayView2<f64>,
    params: &ENNParams,
    flags: &PosteriorFlags,
) -> Result<Option<NeighborData>, ENNError> {
    let n_whatif = x_whatif.nrows();
    let total_n = model.num_obs() + n_whatif;

    if flags.exclude_nearest && total_n <= 1 {
        return Err(ENNError::InvalidParameter(format!(
            "exclude_nearest=True requires at least 2 observations, got {}",
            total_n
        )));
    }

    let search_k =
        (params.k_neighbors as usize + if flags.exclude_nearest { 1 } else { 0 }).min(total_n);

    if search_k == 0 {
        return Ok(None);
    }

    let batch_size = x.nrows();
    let n_train = model.num_obs();
    let k = params.k_neighbors as usize;

    let train_search_k = search_k.min(n_train);
    let (dist2_train, idx_train) = if train_search_k > 0 {
        index_search(model, x, train_search_k as i32, false, flags.tie_neighbors)?
    } else {
        (
            Array2::zeros((batch_size, 0)),
            ndarray::Array2::from_elem((batch_size, 0), -1i64),
        )
    };

    let dist2_whatif = whatif_distances(model, x, x_whatif);

    let n_candidates = dist2_train.ncols() + dist2_whatif.ncols();
    if conditional_ready(&dist2_train, &dist2_whatif, batch_size, n_candidates)?.is_none() {
        return Ok(None);
    }

    let mut dist2_all = Array2::zeros((batch_size, n_candidates));
    let mut ids_all: Vec<Vec<usize>> = Vec::with_capacity(batch_size);

    for i in 0..batch_size {
        let mut combined: Vec<(f64, usize)> = Vec::with_capacity(n_candidates);
        for j in 0..dist2_train.ncols() {
            combined.push((dist2_train[[i, j]], idx_train[[i, j]] as usize));
        }
        for j in 0..dist2_whatif.ncols() {
            combined.push((dist2_whatif[[i, j]], n_train + j));
        }

        let sel_end = search_k.min(combined.len());
        if sel_end > 0 && sel_end < combined.len() {
            combined.select_nth_unstable_by(sel_end - 1, |a, b| a.0.total_cmp(&b.0));
            combined[..sel_end].sort_by(|a, b| a.0.total_cmp(&b.0));
        } else {
            combined.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        let sel: Vec<(f64, usize)> = if flags.exclude_nearest && sel_end > 0 {
            combined[1..sel_end].to_vec()
        } else {
            combined[..sel_end].to_vec()
        };
        let k_actual = k.min(sel.len());
        let sel = &sel[..k_actual];

        let mut row_ids = Vec::with_capacity(k_actual);
        for (col, &(d, idx)) in sel.iter().enumerate() {
            dist2_all[[i, col]] = d;
            row_ids.push(idx);
        }
        ids_all.push(row_ids);
    }

    let k_out = ids_all[0].len();
    if k_out == 0 {
        return Ok(None);
    }

    let y_neighbors = conditional_outcomes(model, y_whatif, &ids_all, batch_size, k_out, n_train);

    let dist2s = dist2_all
        .slice_axis(Axis(1), ndarray::Slice::from(..k_out))
        .to_owned();
    Ok(Some(NeighborData::new(dist2s, ids_all, y_neighbors, k_out)))
}

fn conditional_outcomes(
    model: &ENN,
    y_whatif: &ArrayView2<f64>,
    ids_all: &[Vec<usize>],
    batch_size: usize,
    k_out: usize,
    n_train: usize,
) -> Array2<f64> {
    let num_metrics = model.num_metrics();
    let mut y_neighbors = Array2::zeros((batch_size * k_out, num_metrics));

    for (i, ids_row) in ids_all.iter().enumerate().take(batch_size) {
        let base_idx = i * k_out;
        for (j, &neighbor_idx) in ids_row.iter().enumerate() {
            let source_row = if neighbor_idx < n_train {
                model.rows().row_y(neighbor_idx).expect("row_y")
            } else {
                y_whatif.row(neighbor_idx - n_train).to_owned()
            };
            y_neighbors.row_mut(base_idx + j).assign(&source_row.view());
        }
    }

    y_neighbors
}

#[cfg(test)]
mod tests {
    use super::super::neighbor_dist::distance_matrix;
    use super::*;
    use ndarray::array;

    #[test]
    fn faiss_threshold() {
        let dist2s = array![[0.0, 1.0], [2.0, 3.0]];
        let idx = array![[0i64, 1], [1, 0]];
        let pairs = faiss_row(&dist2s, &idx, 0);
        assert_eq!(pairs, vec![(0.0, 0), (1.0, 1)]);
    }

    #[test]
    fn f64_count() {
        let n = 1024usize;
        let d = 3usize;
        let k = 8usize;
        let mut train_x = Array2::zeros((n, d));
        train_x.column_mut(0).assign(&ndarray::Array1::from(
            (0..n)
                .map(|i| i as f64 / (n as f64 - 1.0))
                .collect::<Vec<_>>(),
        ));
        let train_y = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let (dist2s, idx) = f64_topk(&model, &train_x.view(), k as i32, false, true).unwrap();
        assert_eq!(dist2s.nrows(), n);
        assert_eq!(idx.ncols(), k);
        // Brute top-k with index tie-break for a few spot rows
        for i in [0usize, 16, 500, n - 1] {
            let x_row = train_x.row(i);
            let mut ref_pairs: Vec<(f64, i64)> = (0..n)
                .map(|j| {
                    (
                        squared_l2(x_row, train_x.row(j), false, model.x_scale.view()),
                        j as i64,
                    )
                })
                .collect();
            ref_pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            ref_pairs.truncate(k);
            let got: Vec<i64> = idx.row(i).iter().copied().collect();
            let want: Vec<i64> = ref_pairs.iter().map(|&(_, j)| j).collect();
            assert_eq!(got, want, "row {i}");
        }
    }

    #[test]
    fn f64_search() {
        let n = 320usize;
        let d = 3usize;
        let k = 8usize;
        let mut train_x = Array2::zeros((n, d));
        train_x.column_mut(0).assign(&ndarray::Array1::from(
            (0..n)
                .map(|i| i as f64 / (n as f64 - 1.0))
                .collect::<Vec<_>>(),
        ));
        let train_y = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let (dist2s, idx) = f64_topk(&model, &train_x.view(), k as i32, false, true).unwrap();
        assert_eq!(dist2s.nrows(), n);
        assert_eq!(idx.ncols(), k);
        assert!(dist2s.iter().all(|v| v.is_finite()));
        assert!(idx.iter().all(|&v| v >= 0));
    }

    #[test]
    fn f64_ties() {
        let train_x =
            Array2::from_shape_fn((20, 1), |(i, _)| (i as f64 - 9.5) / 3.0 + 0.01 * (i as f64));
        let train_y =
            Array2::from_shape_fn((20, 1), |(i, _)| ((i as f64 + 1.0) * 0.37 - 2.1) * 100.0);
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let (dist2_batch, idx_batch) = f64_topk(&model, &train_x.view(), 10, false, true).unwrap();
        for i in 0..train_x.nrows() {
            let row = train_x.slice(ndarray::s![i..i + 1, ..]);
            let (dist2_one, idx_one) = f64_topk(&model, &row, 10, false, true).unwrap();
            assert_eq!(idx_batch.row(i).to_vec(), idx_one.row(0).to_vec());
            assert_eq!(dist2_batch.row(i).to_vec(), dist2_one.row(0).to_vec());
        }
    }

    #[test]
    fn f64_data() {
        let train_x =
            Array2::from_shape_fn((20, 1), |(i, _)| (i as f64 - 9.5) / 3.0 + 0.01 * (i as f64));
        let train_y =
            Array2::from_shape_fn((20, 1), |(i, _)| ((i as f64 + 1.0) * 0.37 - 2.1) * 100.0);
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let k = 10usize;
        let (_dist2_on, idx_on) = f64_topk(&model, &train_x.view(), k as i32, false, true).unwrap();
        let _ = f64_topk(&model, &train_x.view(), k as i32, false, false).unwrap();
        for i in 0..train_x.nrows() {
            let x_row = train_x.row(i);
            let mut ref_pairs: Vec<(f64, i64)> = (0..train_x.nrows())
                .map(|j| {
                    (
                        squared_l2(x_row, train_x.row(j), false, model.x_scale.view()),
                        j as i64,
                    )
                })
                .collect();
            ref_pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            ref_pairs.truncate(k);
            let ref_on: Vec<i64> = ref_pairs.iter().map(|&(_, j)| j).collect();
            assert_eq!(idx_on.row(i).to_vec(), ref_on);
        }
    }

    #[test]
    fn f64_self() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let train_y = array![[0.0], [1.0], [1.0]];
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let query = array![[0.0, 0.0]];
        let (dist2s, idx) = f64_topk(&model, &query.view(), 2, true, true).unwrap();
        assert_eq!(dist2s.shape(), [1, 1]);
        assert_eq!(idx.shape(), [1, 1]);
        assert!(dist2s[[0, 0]] > 0.0);
        assert_eq!(idx[[0, 0]], 1);
    }

    #[test]
    fn apply_zeros() {
        let dist2s = array![[0.0, 1.0], [2.0, 3.0]];
        let idx = array![[0i64, 1], [1, 0]];
        let (d, i) = apply_nearest(dist2s.clone(), idx.clone(), true);
        assert_eq!(d.shape(), [2, 1]);
        assert_eq!(i[[0, 0]], 1);
        let (d0, i0) = apply_nearest(
            Array2::from_elem((1, 1), 0.0),
            Array2::from_elem((1, 1), 0i64),
            true,
        );
        assert_eq!(d0.shape(), [1, 0]);
        assert_eq!(i0.shape(), [1, 0]);
        let (d2, i2) = apply_nearest(dist2s.clone(), idx.clone(), false);
        assert_eq!(d2, dist2s);
        assert_eq!(i2, idx);
    }

    #[test]
    fn f64_empty() {
        let train_x = array![[0.0]];
        let train_y = array![[0.0]];
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let (dist2s, idx) = f64_topk(&model, &train_x.view(), 1, true, false).unwrap();
        assert_eq!(dist2s.shape(), [1, 0]);
        assert_eq!(idx.shape(), [1, 0]);
    }

    #[test]
    fn f64_cutoff() {
        let train_x = array![[0.0], [0.0], [1.0], [2.0]];
        let train_y = array![[0.0], [1.0], [2.0], [3.0]];
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let query = array![[0.0]];
        let (_, idx_on) = f64_topk(&model, &query.view(), 2, false, true).unwrap();
        assert_eq!(idx_on.row(0).to_vec(), vec![0, 1]);
    }

    #[test]
    fn f64_cutoff2() {
        let train_x = array![[0.0], [0.0], [0.0], [1.0]];
        let train_y = array![[0.0], [1.0], [2.0], [3.0]];
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let query = array![[0.0]];
        let (_, idx_on) = f64_topk(&model, &query.view(), 2, false, true).unwrap();
        assert_eq!(idx_on.row(0).to_vec(), vec![0, 1]);
    }

    #[test]
    fn index_distances() {
        use super::index_search;

        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let train_y = array![[0.0], [1.0], [1.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        let query = array![[0.0, 0.0]];
        let (dist2s, idx) = index_search(&model, &query.view(), 2, false, true).unwrap();
        assert_eq!(idx[[0, 0]], 0);
        assert!(dist2s[[0, 0]] < 1e-6);
    }

    #[test]
    fn get_batch() {
        use crate::params::{ENNParams, PosteriorFlags};
        use crate::test_helpers::test_model as create_test_model;

        let model = create_test_model();
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let flags = PosteriorFlags::new();
        let empty_x: Array2<f64> = Array2::zeros((0, 2));
        let x_whatif = array![[0.5, 0.5]];
        let y_whatif = array![[1.5]];
        let result = conditional_data(
            &model,
            &empty_x.view(),
            &x_whatif.view(),
            &y_whatif.view(),
            &params,
            &flags,
        );
        assert!(result.is_ok());
        assert!(result.unwrap().is_none());
    }

    #[test]
    fn sq_unscaled() {
        let x = array![[0.0, 0.0], [1.0, 0.0]];
        let y = array![[0.0, 1.0], [1.0, 1.0]];
        let scale = array![1.0, 2.0];
        let d_unscaled = distance_matrix(&x.view(), &y.view(), false, &scale.view());
        assert_eq!(d_unscaled.nrows(), 2);
        assert_eq!(d_unscaled.ncols(), 2);
        let d_scaled = distance_matrix(&x.view(), &y.view(), true, &scale.view());
        assert_eq!(d_scaled.shape(), d_unscaled.shape());
        assert!(d_scaled.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn sq_each() {
        let x = array![[3.0, 4.0]];
        let y = array![[0.0, 0.0]];
        let scale = array![1.0, 1.0];
        let d = distance_matrix(&x.view(), &y.view(), false, &scale.view());
        assert_eq!(d.nrows(), 1);
        assert_eq!(d.ncols(), 1);
        assert!((d[[0, 0]] - 25.0).abs() < 1e-9);
    }

    #[test]
    fn sq_cols() {
        let x = array![[1.0, 2.0]];
        let y = Array2::<f64>::zeros((1, 2));
        let scale = array![1.0, 1.0];
        let d = distance_matrix(&x.view(), &y.view(), false, &scale.view());
        assert_eq!(d[[0, 0]], 5.0);
    }

    #[test]
    fn dist2s_block() {
        let train_x = array![[0.0], [1.0], [2.0]];
        let train_y = array![[0.0], [1.0], [2.0]];
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let query = array![[0.5]];
        let idx = array![[0i64, 1]];
        let dist2s = dist2s_indices(&model, &query.view(), &idx);
        let block = distance_matrix(&query.view(), &train_x.view(), false, &array![1.0].view());
        assert!((dist2s[[0, 0]] - block[[0, 0]]).abs() < 1e-12);
        assert!((dist2s[[0, 1]] - block[[0, 1]]).abs() < 1e-12);
    }

    #[test]
    fn sq_unscaled2() {
        let x = array![[0.0, 0.0]];
        let y = array![[2.0, 0.0]];
        let scale = array![2.0, 1.0];
        let d0 = distance_matrix(&x.view(), &y.view(), false, &scale.view());
        let d1 = distance_matrix(&x.view(), &y.view(), true, &scale.view());
        assert!((d0[[0, 0]] - 4.0).abs() < 1e-12);
        assert!((d1[[0, 0]] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn pool_certify() {
        use super::Pool;
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 0.0]];
        let train_y = array![[0.0], [1.0], [2.0], [3.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        let query = array![[0.1, 0.0]];
        let pool = Pool::search(&model, &query.view(), 2, false).unwrap();
        let top = pool.certify(&model, &query.view(), true).unwrap();
        assert_eq!(top.idx().row(0).to_vec(), vec![0, 1]);
        assert!((top.dist2s()[[0, 0]] - 0.01).abs() < 1e-12);
        let (d, i) = top.into_parts();
        assert_eq!(d.shape(), &[1, 2]);
        assert_eq!(i[[0, 1]], 1);
    }

    #[test]
    fn pool_fallback() {
        use super::Pool;
        let n = 16usize;
        let train_x = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
        let train_y = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        let query = array![[0.25]];
        // Artificial uncertified pool: omits nearest neighbor 0 and has b32 =
        // 0.0
        let pool = Pool {
            idx: array![[5i64, 6, 7]],
            dist2_f32: array![[0.0, 0.0, 0.0]],
            search_k: 2,
            exclude_nearest: false,
        };
        let top = pool.certify(&model, &query.view(), true).unwrap();
        assert_eq!(top.idx().row(0).to_vec(), vec![0, 1]);
        assert!((top.dist2s()[[0, 0]] - 0.0625).abs() < 1e-12);
    }

    #[test]
    fn pool_geometry() {
        use super::Pool;
        use baux::semantics::neighbor::DistanceMetric;
        let train_x = array![[0.0], [1.0], [3.0], [10.0]];
        let train_y = array![[0.0], [1.0], [2.0], [3.0]];
        let base = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        assert_eq!(base.geometry(), DistanceMetric::Euclidean);
        let query = array![[0.1]];
        for m in [
            DistanceMetric::Conformal { local_k: 1 },
            DistanceMetric::Hyperbolic { local_k: 1 },
            DistanceMetric::Wasserstein { local_k: 1 },
        ] {
            let model = base.clone().with_geometry(m);
            assert_eq!(model.geometry(), m);
            let pool = Pool::search(&model, &query.view(), 2, false).unwrap();
            let top = pool.certify(&model, &query.view(), true).unwrap();
            assert_eq!(top.idx().ncols(), 2);
            assert!(top.dist2s().iter().all(|v| v.is_finite() && *v >= 0.0));
        }
    }
}

fn whatif_distances(model: &ENN, x: &ArrayView2<f64>, x_whatif: &ArrayView2<f64>) -> Array2<f64> {
    if x_whatif.nrows() > 0 {
        super::neighbor_dist::distance_matrix(x, x_whatif, model.scale_x, &model.x_scale.view())
    } else {
        Array2::zeros((x.nrows(), 0))
    }
}
