use std::sync::Arc;

use baux::semantics::neighbor::{
    DistanceMetric, MetricBound, PoolBound, certify_metric, is_certified, local_scales,
    metric_delta,
};
use ndarray::ArrayView1;

use super::tie_break::topk_dists;
pub use crate::distance::{ScaleInfo, distance_matrix, squared_l2};
use crate::error::ENNError;
use crate::model::ENN;

pub(crate) fn row_query(model: &ENN, x_row: ArrayView1<f64>) -> Vec<f64> {
    let n_train = model.num_obs();
    (0..n_train)
        .map(|j| {
            let t = model.rows().row_x(j).expect("row_x");
            squared_l2(x_row, t.view(), model.scale_x, model.x_scale.view())
        })
        .collect()
}

pub(crate) fn train_scales(
    model: &ENN,
    metric: DistanceMetric,
) -> Result<Option<ScaleInfo>, ENNError> {
    let local_k = match metric {
        DistanceMetric::Euclidean => return Ok(None),
        DistanceMetric::Conformal { local_k }
        | DistanceMetric::Hyperbolic { local_k }
        | DistanceMetric::Wasserstein { local_k } => local_k.max(1),
    };
    if metric == model.dist_metric
        && let Some(cached) = model.scale_cache.get()
    {
        return Ok(Some(cached.clone()));
    }
    let n = model.num_obs();
    let d2 = if let Some(tx) = model.x_opt() {
        distance_matrix(&tx, &tx, model.scale_x, &model.x_scale.view())
    } else {
        let ids: Vec<usize> = (0..n).collect();
        let (tx, _, _) = model.rows().train_rows(&ids)?;
        distance_matrix(&tx.view(), &tx.view(), model.scale_x, &model.x_scale.view())
    };
    let sc: Arc<[f64]> = local_scales(n, local_k, |r, c| d2[[r, c]])
        .into_iter()
        .map(|s2| s2.max(1.0e-12).sqrt())
        .collect::<Vec<_>>()
        .into();
    let s_min = sc.iter().copied().fold(f64::INFINITY, f64::min).max(1.0e-6);
    let s_max = sc.iter().copied().fold(1.0e-6_f64, f64::max).max(s_min);
    let info = (sc, local_k, s_min, s_max);
    if metric == model.dist_metric {
        let _ = model.scale_cache.set(info.clone());
    }
    Ok(Some(info))
}

pub(crate) fn metric_row(
    model: &ENN,
    q_row: ArrayView1<'_, f64>,
    pairs: &[(f64, i64)],
    (k, skip, pool, tie): (usize, usize, PoolBound, bool),
    (metric, sc, local_k, s_min, s_max): (DistanceMetric, &[f64], usize, f64, f64),
) -> Vec<(f64, i64)> {
    let mut pos_d2: Vec<f64> = pairs
        .iter()
        .map(|&(d, _)| d)
        .filter(|&d| d.is_finite() && d > 0.0)
        .collect();
    pos_d2.sort_by(f64::total_cmp);
    let scale_certified = (pos_d2.len() >= local_k
        && is_certified(pos_d2[local_k.saturating_sub(1)], pool))
        || !pool.b32.is_finite();
    if !tie && scale_certified {
        let s_query = pos_d2
            .get(local_k.saturating_sub(1))
            .or_else(|| pos_d2.last())
            .map(|&d2| d2.max(1.0e-12).sqrt())
            .unwrap_or(s_min)
            .max(1.0e-6);
        let cands: Vec<(f64, i64)> = pairs
            .iter()
            .map(|&(d2, t)| (metric_delta(metric, d2, s_query, sc[t as usize]), t))
            .collect();
        let mb = MetricBound {
            pool,
            s_query,
            s_min,
            s_max,
        };
        if let Some(top) = certify_metric(metric, &cands, k, mb) {
            return top;
        }
    }
    let d2_all = row_query(model, q_row);
    let mut all_pos: Vec<f64> = d2_all
        .iter()
        .copied()
        .filter(|&d| d.is_finite() && d > 0.0)
        .collect();
    all_pos.sort_by(f64::total_cmp);
    let sq = all_pos
        .get(local_k.min(all_pos.len()).saturating_sub(1))
        .map(|&d2| d2.max(1.0e-12).sqrt())
        .unwrap_or(s_min)
        .max(1.0e-6);
    let dm: Vec<f64> = d2_all
        .iter()
        .enumerate()
        .map(|(t, &d2)| metric_delta(metric, d2, sq, sc[t]))
        .collect();
    topk_dists(&dm, (k + skip).min(sc.len()), true)
        .into_iter()
        .skip(skip)
        .take(k)
        .map(|t| (dm[t], t as i64))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use baux::semantics::neighbor::DistanceMetric;
    use ndarray::array;

    use crate::IndexDriver;
    use crate::model::ENN;

    #[test]
    fn distances_match() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0]];
        let train_y = array![[0.0], [1.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        let dists = crate::posterior::neighbor_dist::row_query(&model, array![0.5, 0.0].view());
        assert_eq!(dists.len(), 2);
        let d = crate::posterior::neighbor_dist::squared_l2(
            array![0.0, 0.0, 1.0, 2.0, 3.0].view(),
            array![1.0, 0.0, 1.0, 2.0, 1.0].view(),
            false,
            array![1.0, 1.0, 1.0, 1.0, 1.0].view(),
        );
        assert!((d - 5.0).abs() < 1e-12);
    }

    #[test]
    fn scale_cache() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]];
        let train_y = array![[0.0], [1.0], [2.0]];
        let m = DistanceMetric::Conformal { local_k: 1 };
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact)
            .unwrap()
            .with_geometry(m);
        let s1 = super::train_scales(&model, m).unwrap().unwrap();
        let cloned = model.clone();
        let s2 = super::train_scales(&cloned, m).unwrap().unwrap();
        assert!(Arc::ptr_eq(&s1.0, &s2.0));
        let grown = model
            .append_cow(&array![[6.0, 0.0]].view(), &array![[3.0]].view(), None)
            .unwrap();
        let s3 = super::train_scales(&grown, m).unwrap().unwrap();
        assert!(!Arc::ptr_eq(&s1.0, &s3.0));
        assert_eq!(s3.0.len(), 4);
    }

    #[test]
    fn scale_incremental() {
        let rows = array![
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 2.0, -1.0],
            [3.0, 1.0, 0.5],
            [-2.0, 0.5, 2.0],
            [0.25, 0.1, 1.1]
        ];
        let ys = array![[0.0], [1.0], [1.0], [2.0], [3.0], [4.0], [5.0]];
        for metric in [
            DistanceMetric::Conformal { local_k: 2 },
            DistanceMetric::Hyperbolic { local_k: 3 },
            DistanceMetric::Wasserstein { local_k: 2 },
        ] {
            for scale_x in [false, true] {
                let batch = ENN::new(rows.clone(), ys.clone(), None, scale_x, IndexDriver::Exact)
                    .unwrap()
                    .with_geometry(metric);
                let mut inc = ENN::new(
                    rows.slice(ndarray::s![0..2, ..]).to_owned(),
                    ys.slice(ndarray::s![0..2, ..]).to_owned(),
                    None,
                    scale_x,
                    IndexDriver::Exact,
                )
                .unwrap()
                .with_geometry(metric);
                for r in 2..rows.nrows() {
                    inc = inc
                        .append_cow(
                            &rows.slice(ndarray::s![r..r + 1, ..]),
                            &ys.slice(ndarray::s![r..r + 1, ..]),
                            None,
                        )
                        .unwrap();
                }
                let sb = super::train_scales(&batch, metric).unwrap().unwrap();
                let si = super::train_scales(&inc, metric).unwrap().unwrap();
                assert_eq!(sb.0.len(), si.0.len());
                for (a, b) in sb.0.iter().zip(si.0.iter()) {
                    assert!(
                        (a - b).abs() <= 1e-12,
                        "mismatch {a} vs {b} for {metric:?} scale_x={scale_x}"
                    );
                }
            }
        }
        // Verify RadiiTable f32 incremental extension matches full rebuild.
        let pts: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0, 3.0, 1.0, -2.0, 0.5];
        let w = [1.0_f32, 2.5_f32];
        let n = pts.len() / 2;
        let full = baux::semantics::neighbor::RadiiTable::build(n, 3, |i, j| {
            baux::semantics::neighbor::ard_dist::<f32>(
                &pts[i * 2..(i + 1) * 2],
                &pts[j * 2..(j + 1) * 2],
                &w,
            )
        });
        let mut inc = baux::semantics::neighbor::RadiiTable::empty(3);
        for step in 0..n {
            let cur = step + 1;
            inc = inc.extend(1, |i, j| {
                debug_assert!(i < cur && j < cur);
                baux::semantics::neighbor::ard_dist::<f32>(
                    &pts[i * 2..(i + 1) * 2],
                    &pts[j * 2..(j + 1) * 2],
                    &w,
                )
            });
        }
        assert_eq!(full.radii(), inc.radii());
    }
}
