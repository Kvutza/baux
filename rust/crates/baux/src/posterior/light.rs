//! Fused posterior fast path when yvar is absent and observation_noise is off.

use ndarray::{Array2, ArrayView2, Axis};

use crate::error::{ENNError, EPS_VAR};
use crate::model::ENN;
use crate::params::{ENNParams, PosteriorFlags};

use super::weighted::law_components;
use super::{empty_internals, index_search};

pub(crate) type PosteriorLightOut = (
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<i64>,
);

pub(crate) fn index_array(idx: &[Vec<usize>]) -> Array2<i64> {
    let n_query = idx.len();
    let k = idx.first().map(|r| r.len()).unwrap_or(0);
    let mut out = Array2::from_elem((n_query, k), -1i64);
    for (i, row) in idx.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            out[[i, j]] = v as i64;
        }
    }
    out
}

pub(super) fn search_k(
    model: &ENN,
    params: &ENNParams,
    exclude_nearest: bool,
) -> Result<usize, ENNError> {
    if exclude_nearest && model.num_obs() <= 1 {
        return Err(ENNError::InvalidParameter(format!(
            "exclude_nearest=True requires at least 2 observations, got {}",
            model.num_obs()
        )));
    }
    Ok(if exclude_nearest {
        (params.k_neighbors as usize + 1).min(model.num_obs())
    } else {
        (params.k_neighbors as usize).min(model.num_obs())
    })
}

struct RowOutputs<'a> {
    mu: &'a mut [f64],
    se: &'a mut [f64],
    epi: &'a mut [f64],
    ale: &'a mut [f64],
}

#[allow(clippy::too_many_arguments)]
fn fuse_row(
    model: &ENN,
    dist_row: ndarray::ArrayView1<'_, f64>,
    idx_row: ndarray::ArrayView1<'_, i64>,
    params: &ENNParams,
    adapt_neighbors: bool,
    valid_k: usize,
    w: &mut [f64],
    out: &mut RowOutputs<'_>,
) {
    let epistemic_scale = params.epistemic_scale;
    let aleatoric_scale = params.aleatoric_scale;
    let k_used = if adapt_neighbors {
        let mut prefix = crate::semantics::neighbor::Prefix::default();
        for j in 0..valid_k {
            prefix = prefix.push(
                (j + 1) as u32,
                dist_row[j],
                epistemic_scale,
                aleatoric_scale,
            );
        }
        (prefix.count as usize).clamp(1, valid_k)
    } else {
        valid_k
    };

    let mut norm = 0.0;
    for j in 0..k_used {
        let var_total = EPS_VAR + epistemic_scale * dist_row[j] + aleatoric_scale;
        w[j] = 1.0 / var_total;
        norm += w[j];
    }
    let inv_norm = 1.0 / norm;
    let mut dist_var = 0.0;
    let mut sq_noise = 0.0;
    for j in 0..k_used {
        let w_norm = w[j] * inv_norm;
        dist_var += w_norm * dist_row[j];
        sq_noise += w_norm * w_norm * aleatoric_scale;
    }
    let law = model.uncertainty_law();
    let y_scale = model.output_scale();
    let y_opt = model.y_opt();

    for m in 0..model.num_metrics() {
        let mut mu_val = 0.0;
        if let Some(y_view) = y_opt {
            for j in 0..k_used {
                mu_val += (w[j] * inv_norm) * y_view[[idx_row[j] as usize, m]];
            }
        } else {
            for j in 0..k_used {
                let y_row = model.rows().row_y(idx_row[j] as usize).expect("row_y");
                mu_val += (w[j] * inv_norm) * y_row[m];
            }
        }
        out.mu[m] = mu_val;
        let (se_val, epi_val, ale_val) = law_components(
            law,
            inv_norm,
            dist_var,
            aleatoric_scale,
            sq_noise,
            epistemic_scale,
            false,
            y_scale[m],
        );
        out.se[m] = se_val;
        out.epi[m] = epi_val;
        out.ale[m] = ale_val;
    }
}

fn fuse_se(
    model: &ENN,
    dist2s: &ArrayView2<f64>,
    idx: &ArrayView2<i64>,
    params: &ENNParams,
    adapt_neighbors: bool,
) -> PosteriorLightOut {
    let n_query = dist2s.nrows();
    let k = dist2s.ncols();
    let num_metrics = model.num_metrics();

    let mut mu = Array2::zeros((n_query, num_metrics));
    let mut se = Array2::zeros((n_query, num_metrics));
    let mut se_epi = Array2::zeros((n_query, num_metrics));
    let mut se_ale = Array2::zeros((n_query, num_metrics));
    let mut idx_out = Array2::from_elem((n_query, k), -1i64);
    let mut w = vec![0.0f64; k];

    for i in 0..n_query {
        let dist_row = dist2s.row(i);
        let idx_row = idx.row(i);
        let valid_k = (0..k)
            .take_while(|&j| idx_row[j] >= 0 && dist_row[j].is_finite())
            .count();
        for j in 0..k {
            idx_out[[i, j]] = idx_row[j];
        }
        if valid_k == 0 {
            for m in 0..num_metrics {
                se[[i, m]] = 1.0;
                se_epi[[i, m]] = 1.0;
            }
            continue;
        }
        let mut out = RowOutputs {
            mu: mu.row_mut(i).into_slice().expect("contiguous mu"),
            se: se.row_mut(i).into_slice().expect("contiguous se"),
            epi: se_epi.row_mut(i).into_slice().expect("contiguous se_epi"),
            ale: se_ale.row_mut(i).into_slice().expect("contiguous se_ale"),
        };
        fuse_row(
            model,
            dist_row,
            idx_row,
            params,
            adapt_neighbors,
            valid_k,
            &mut w,
            &mut out,
        );
    }

    (mu, se, se_epi, se_ale, idx_out)
}

/// Fused index_search + mu/se for the no-yvar, no-observation-noise posterior
/// path.
pub(crate) fn compute_light(
    model: &ENN,
    x: &ArrayView2<f64>,
    params: &ENNParams,
    flags: &PosteriorFlags,
) -> Result<PosteriorLightOut, ENNError> {
    if x.ncols() != model.num_dim() {
        return Err(ENNError::InvalidShape {
            expected: vec![x.nrows(), model.num_dim()],
            got: x.shape().to_vec(),
        });
    }

    let batch_size = x.nrows();
    if model.num_obs() == 0 {
        let internals = empty_internals(model, batch_size);
        return Ok((
            internals.mu,
            internals.se,
            internals.se_epi,
            internals.se_ale,
            index_array(&internals.idx),
        ));
    }

    let search_k = search_k(model, params, flags.exclude_nearest)?;
    if search_k == 0 {
        let internals = empty_internals(model, batch_size);
        return Ok((
            internals.mu,
            internals.se,
            internals.se_epi,
            internals.se_ale,
            index_array(&internals.idx),
        ));
    }

    let available_k = if flags.exclude_nearest {
        search_k.saturating_sub(1)
    } else {
        search_k
    };
    let k = (params.k_neighbors as usize).min(available_k);
    if k == 0 {
        let internals = empty_internals(model, batch_size);
        return Ok((
            internals.mu,
            internals.se,
            internals.se_epi,
            internals.se_ale,
            index_array(&internals.idx),
        ));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    if model.backend_driver().is_cuda()
        && model.uncertainty_law() == baux::semantics::neighbor::UncertaintyLaw::InversePrecision
        && model.geometry() == baux::semantics::neighbor::DistanceMetric::Euclidean
        && !flags.adaptive_neighbors
        && !flags.tie_neighbors
        && !x.is_empty()
    {
        let synced = model.synced_backend()?;
        if let (Some(index), Some(train_y)) = (synced.memory_index(), model.y_opt()) {
            return index
                .cuda_posterior(
                    x,
                    &train_y,
                    &model.output_scale().view(),
                    search_k,
                    k,
                    usize::from(flags.exclude_nearest),
                    params.epistemic_scale,
                    params.aleatoric_scale,
                )
                .map_err(|error| ENNError::InvalidParameter(error.to_string()));
        }
    }

    let (dist2s_full, idx_full) = {
        index_search(
            model,
            x,
            search_k as i32,
            flags.exclude_nearest,
            flags.tie_neighbors,
        )?
    };

    let dist2s = dist2s_full.slice_axis(Axis(1), ndarray::Slice::from(..k));
    let idx = idx_full.slice_axis(Axis(1), ndarray::Slice::from(..k));
    Ok(fuse_se(
        model,
        &dist2s,
        &idx,
        params,
        flags.adaptive_neighbors,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::test_model as create_test_model;
    use crate::index::IndexDriver;
    use crate::model::ENN;
    use crate::posterior::compute_internals;
    use ndarray::array;

    #[test]
    fn test_001() {
        let n = 32;
        let d = 4;
        let m = 2;
        let train_x = Array2::from_shape_fn((n, d), |(i, j)| (i as f64 * 0.1) + (j as f64 * 0.01));
        let train_y = Array2::from_shape_fn((n, m), |(i, j)| (i as f64) + (j as f64));
        let model = ENN::new(train_x.clone(), train_y, None, false, IndexDriver::Exact).unwrap();
        let params = ENNParams::new(5, 1.0, 0.1).unwrap();
        let flags = PosteriorFlags::new();

        let (mu_light, se_light, se_epi_light, se_ale_light, idx_light) =
            compute_light(&model, &train_x.view(), &params, &flags).unwrap();
        let full = compute_internals(&model, &train_x.view(), &params, &flags).unwrap();

        assert_eq!(mu_light.shape(), full.mu.shape());
        assert_eq!(se_light.shape(), full.se.shape());
        assert!(
            (mu_light - &full.mu)
                .mapv(f64::abs)
                .iter()
                .all(|&d| d < 1e-12)
        );
        assert!(
            (se_light - &full.se)
                .mapv(f64::abs)
                .iter()
                .all(|&d| d < 1e-12)
        );
        assert!(
            (se_epi_light - &full.se_epi)
                .mapv(f64::abs)
                .iter()
                .all(|&d| d < 1e-12)
        );
        assert!(
            (se_ale_light - &full.se_ale)
                .mapv(f64::abs)
                .iter()
                .all(|&d| d < 1e-12)
        );
        assert_eq!(idx_light, index_array(&full.idx));
    }

    #[test]
    fn search_rules() {
        let model = ENN::new(
            array![[0.0, 0.0]],
            array![[1.0]],
            None,
            false,
            IndexDriver::Exact,
        )
        .unwrap();
        let params = ENNParams::new(1, 1.0, 0.1).unwrap();
        assert!(search_k(&model, &params, true).is_err());
        assert_eq!(search_k(&model, &params, false).unwrap(), 1);
    }

    #[test]
    fn test_003() {
        let nested = vec![vec![0usize, 2], vec![1, 3]];
        let arr = index_array(&nested);
        assert_eq!(arr[[0, 0]], 0);
        assert_eq!(arr[[1, 1]], 3);
        let empty = index_array(&[]);
        assert_eq!(empty.shape(), &[0, 0]);
    }

    #[test]
    fn test_004() {
        let model = create_test_model();
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let flags = PosteriorFlags::new();
        let empty_query: Array2<f64> = Array2::zeros((0, 2));
        let (mu, se, _se_epi, _se_ale, idx) =
            compute_light(&model, &empty_query.view(), &params, &flags).unwrap();
        assert_eq!(mu.nrows(), 0);
        assert_eq!(se.nrows(), 0);
        assert!(idx.is_empty());
    }

    #[test]
    fn test_005() {
        let model = create_test_model();
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let flags = PosteriorFlags::new();
        let bad_query = array![[0.5]];
        assert!(compute_light(&model, &bad_query.view(), &params, &flags).is_err());
    }

    #[test]
    fn test_006() {
        let model = ENN::new(
            Array2::zeros((0, 2)),
            Array2::zeros((0, 1)),
            None,
            false,
            IndexDriver::Exact,
        )
        .unwrap();
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let flags = PosteriorFlags::new();
        let query = array![[0.5, 0.5]];
        let (mu, se, _se_epi, _se_ale, idx) =
            compute_light(&model, &query.view(), &params, &flags).unwrap();
        assert_eq!(mu.nrows(), 1);
        assert_eq!(se.nrows(), 1);
        assert_eq!(idx.nrows(), 1);
    }

    #[test]
    fn test_007() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let train_y = array![[1.0], [2.0], [3.0], [4.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let flags = PosteriorFlags::new();
        let all: Vec<usize> = (0..model.len()).collect();
        let (tx, _, _) = model.rows().train_rows(&all).unwrap();
        let (mu_light, se_light, _se_epi_light, _se_ale_light, idx_light) =
            compute_light(&model, &tx.view(), &params, &flags).unwrap();
        let dist2s = array![[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [1.0, 2.0]];
        let idx = array![[0, 1], [1, 0], [2, 3], [3, 2]];
        let (mu, se, _se_epi, _se_ale, idx_out) =
            fuse_se(&model, &dist2s.view(), &idx.view(), &params, false);
        assert_eq!(mu.nrows(), 4);
        assert_eq!(se.nrows(), 4);
        assert_eq!(idx_out.shape(), &[4, 2]);
        assert!(mu.iter().all(|v| v.is_finite()));
        assert!(se.iter().all(|&v| v > 0.0));
        assert_eq!(mu_light.nrows(), 4);
        assert_eq!(se_light.nrows(), 4);
        assert_eq!(idx_light.nrows(), 4);
    }

    #[test]
    fn test_008() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let train_y = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let model = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let flags = PosteriorFlags::new();
        let all: Vec<usize> = (0..model.len()).collect();
        let (tx, _, _) = model.rows().train_rows(&all).unwrap();
        let (mu, se, _se_epi, _se_ale, idx) =
            compute_light(&model, &tx.view(), &params, &flags).unwrap();
        assert_eq!(mu.ncols(), 2);
        assert_eq!(se.ncols(), 2);
        assert_eq!(idx.ncols(), 2);
        assert!(mu.iter().all(|v| v.is_finite()));
        assert!(se.iter().all(|&v| v > 0.0));
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn metal_cpu2() {
        fn metal_unavailable4(error: &str) -> bool {
            error.contains("no default Metal device found")
        }

        let train_x =
            Array2::from_shape_fn((257, 7), |(i, j)| ((i * 37 + j * 13) % 503) as f64 / 503.0);
        let train_y =
            Array2::from_shape_fn((257, 3), |(i, j)| ((i * 11 + j * 29) % 101) as f64 / 17.0);
        let query = Array2::from_shape_fn((65, 7), |(i, j)| {
            ((i * 19 + j * 7 + 3) % 509) as f64 / 509.0
        });
        let cpu = ENN::new(
            train_x.clone(),
            train_y.clone(),
            None,
            false,
            IndexDriver::Exact,
        )
        .unwrap();
        let metal = match ENN::new(train_x, train_y, None, false, IndexDriver::Metal) {
            Ok(model) => model,
            Err(error) if metal_unavailable4(&error.to_string()) => return,
            Err(error) => panic!("{error}"),
        };
        let params = ENNParams::new(17, 0.7, 0.13).unwrap();
        let flags = PosteriorFlags::new().tie_neighbors(false);
        let cpu = compute_light(&cpu, &query.view(), &params, &flags).unwrap();
        let metal = compute_light(&metal, &query.view(), &params, &flags).unwrap();
        assert_eq!(cpu.4, metal.4);
        for (reference, actual) in cpu.0.iter().zip(metal.0.iter()) {
            assert!((reference - actual).abs() <= 2.0e-5 * (1.0 + reference.abs()));
        }
        for (reference, actual) in cpu.1.iter().zip(metal.1.iter()) {
            assert!((reference - actual).abs() <= 2.0e-5 * (1.0 + reference.abs()));
        }
    }

    #[test]
    fn bias_variance() {
        use crate::posterior::{PullPool, predict_model};
        use baux::semantics::neighbor::UncertaintyLaw;
        use baux::semantics::neighbor::query::posterior_topk;

        struct SlicePool<'a>(&'a Array2<f64>);
        impl PullPool for SlicePool<'_> {
            fn num_candidates(&self) -> usize {
                self.0.nrows()
            }
            fn num_dim(&self) -> usize {
                self.0.ncols()
            }
            fn write_row(&self, idx: usize, dst: &mut [f64]) {
                dst.copy_from_slice(self.0.row(idx).as_slice().unwrap());
            }
        }

        let base_x = array![[0.0, 0.0], [1.0, 1.0]];
        let base_y = array![[1.0], [3.0]];
        let mut dup_x = Array2::zeros((9, 2));
        let mut dup_y = Array2::zeros((9, 1));
        for i in 0..8 {
            dup_y[[i, 0]] = 1.0;
        }
        dup_x[[8, 0]] = 1.0;
        dup_x[[8, 1]] = 1.0;
        dup_y[[8, 0]] = 3.0;

        let q = array![[0.3, 0.0]];
        let params = ENNParams::new(8, 2.0, 0.0).unwrap();
        let flags = PosteriorFlags::new();

        // InversePrecision shrinks epistemic SE under duplicate copies.
        let inv1 = ENN::new(
            base_x.clone(),
            base_y.clone(),
            None,
            false,
            IndexDriver::Exact,
        )
        .unwrap();
        let inv8 = ENN::new(dup_x, dup_y, None, false, IndexDriver::Exact).unwrap();
        let p_inv1 = compute_light(&inv1, &q.view(), &params, &flags).unwrap();
        let p_inv8 = compute_light(&inv8, &q.view(), &params, &flags).unwrap();
        assert!(p_inv8.2[[0, 0]] < p_inv1.2[[0, 0]]);

        // BiasVariance keeps epistemic SE invariant across 1 vs 8 duplicate
        // anchors.
        let pure1 = ENN::new(
            array![[0.0, 0.0]],
            array![[1.0]],
            None,
            false,
            IndexDriver::Exact,
        )
        .unwrap()
        .with_law(UncertaintyLaw::BiasVariance);
        let pure8 = ENN::new(
            Array2::zeros((8, 2)),
            Array2::from_elem((8, 1), 1.0),
            None,
            false,
            IndexDriver::Exact,
        )
        .unwrap()
        .with_law(UncertaintyLaw::BiasVariance);
        let b1 = compute_light(&pure1, &q.view(), &params, &flags).unwrap();
        let b8 = compute_light(&pure8, &q.view(), &params, &flags).unwrap();
        assert!((b1.2[[0, 0]] - b8.2[[0, 0]]).abs() < 1e-12);

        // Exact parity across light, compute_internals, streaming, and
        // semantics.
        let m_bv = ENN::new(base_x, base_y, None, false, IndexDriver::Exact)
            .unwrap()
            .with_law(UncertaintyLaw::BiasVariance);
        let p_noisy = ENNParams::new(2, 1.5, 0.25).unwrap();
        let light = compute_light(&m_bv, &q.view(), &p_noisy, &flags).unwrap();
        let full = compute_internals(&m_bv, &q.view(), &p_noisy, &flags).unwrap();
        let stream = predict_model(&m_bv, &p_noisy, false, None, &SlicePool(&q)).unwrap();
        assert!((light.1[[0, 0]] - full.se[[0, 0]]).abs() < 1e-12);
        assert!((light.2[[0, 0]] - full.se_epi[[0, 0]]).abs() < 1e-12);
        assert!((light.3[[0, 0]] - full.se_ale[[0, 0]]).abs() < 1e-12);
        assert!((stream.se[[0, 0]] - full.se[[0, 0]]).abs() < 1e-12);

        let topk = [(0.09_f64, 0u32), (1.49_f64, 1u32)];
        let sem = posterior_topk::<{ UncertaintyLaw::BiasVariance.tag() }, f64>(
            &topk,
            &[1.0, 3.0],
            None,
            1.5,
            0.25,
            m_bv.output_scale()[0],
            false,
        );
        assert!((light.0[[0, 0]] - sem.mu).abs() < 1e-12);
        assert!((light.1[[0, 0]] - sem.se_total).abs() < 1e-12);
        assert!((light.2[[0, 0]] - sem.se_epi).abs() < 1e-12);
        assert!((light.3[[0, 0]] - sem.se_ale).abs() < 1e-12);
    }
}
