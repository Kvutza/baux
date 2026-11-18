use super::*;
use crate::model::ENN;
use crate::test_helpers::test_model as create_test_model;
use ndarray::ArrayView2;
use ndarray::array;

fn assert_fill<F>(model: &ENN, paramss: Vec<ENNParams>, mut run: F)
where
    F: FnMut(
        &ENN,
        &ArrayView2<f64>,
        &[ENNParams],
        &PosteriorFlags,
        &mut Array3<f64>,
        &mut Array3<f64>,
        &mut Array3<f64>,
        &mut Array3<f64>,
    ) -> Result<(), ENNError>,
{
    let flags = PosteriorFlags::new();
    let query = array![[0.5, 0.5]];
    let (bs, np) = (query.nrows(), paramss.len());
    let mut mu_all = Array3::zeros((np, bs, model.num_metrics()));
    let mut se_all = Array3::zeros((np, bs, model.num_metrics()));
    let mut se_epi_all = Array3::zeros((np, bs, model.num_metrics()));
    let mut se_ale_all = Array3::zeros((np, bs, model.num_metrics()));
    assert!(
        run(
            model,
            &query.view(),
            &paramss,
            &flags,
            &mut mu_all,
            &mut se_all,
            &mut se_epi_all,
            &mut se_ale_all
        )
        .is_ok()
    );
    assert_eq!(mu_all.shape(), &[np, bs, 1]);
    assert_eq!(se_all.shape(), &[np, bs, 1]);
    assert_eq!(se_epi_all.shape(), &[np, bs, 1]);
    assert_eq!(se_ale_all.shape(), &[np, bs, 1]);
}

#[test]
fn posterior_query() {
    let model = create_test_model();
    let params = ENNParams::new(2, 1.0, 0.1).unwrap();
    let flags = PosteriorFlags::new();
    let query = array![[0.5, 0.5]];

    let result = model.posterior(&query.view(), &params, &flags);
    assert!(result.is_ok());

    let posterior = result.unwrap();
    assert_eq!(posterior.mu.len(), 1);
    assert!(posterior.mu[[0, 0]] > 0.0 && posterior.mu[[0, 0]] < 2.0);
    assert!(posterior.se[[0, 0]] > 0.0);
}

#[test]
fn batch_shape() {
    let model = create_test_model();
    let params1 = ENNParams::new(2, 1.0, 0.1).unwrap();
    let params2 = ENNParams::new(2, 2.0, 0.2).unwrap();
    let paramss = vec![params1, params2];
    let flags = PosteriorFlags::new();
    let query = array![[0.5, 0.5]];

    let result = model.batch_posterior(&query.view(), &paramss, &flags);
    assert!(result.is_ok());

    let posterior = result.unwrap();
    assert_eq!(posterior.mu.shape(), &[2, 1, 1]);
}

#[test]
fn draw_shape() {
    let model = create_test_model();
    let params = ENNParams::new(2, 1.0, 0.1).unwrap();
    let flags = PosteriorFlags::new();
    let query = array![[0.5, 0.5]];
    let seeds = vec![1i64, 2, 3];

    let result = model.posterior_draw(&query.view(), &params, &seeds, &flags);
    assert!(result.is_ok());

    let (draws, idx) = result.unwrap();
    assert_eq!(draws.shape(), &[3, 1, 1]);
    assert_eq!(idx.len(), 1);
}

#[test]
fn empty_state() {
    let model = create_test_model();
    let internals = empty_internals(&model, 5);

    assert_eq!(internals.idx.len(), 5);
    assert!(internals.idx.iter().all(|v| v.is_empty()));
    assert_eq!(internals.mu.shape(), &[5, 1]);
    assert_eq!(internals.se.shape(), &[5, 1]);
    assert_eq!(internals.se_epi.shape(), &[5, 1]);
    assert_eq!(internals.se_ale.shape(), &[5, 1]);
    assert!(
        (internals.se - &internals.se_epi)
            .mapv(f64::abs)
            .iter()
            .all(|&d| d < 1e-12)
    );
    assert!(internals.se_ale.iter().all(|&v| v == 0.0));
}

#[test]
fn internal_shape() {
    let model = create_test_model();
    let params = ENNParams::new(2, 1.0, 0.1).unwrap();
    let flags = PosteriorFlags::new();
    let query = array![[0.5, 0.5]];

    let result = compute_internals(&model, &query.view(), &params, &flags);
    assert!(result.is_ok());

    let internals = result.unwrap();
    assert_eq!(internals.mu.nrows(), 1);
    assert_eq!(internals.mu.ncols(), 1);
}

#[test]
fn empty_rejected() {
    let model = create_test_model();
    let flags = PosteriorFlags::new();
    let query = array![[0.5, 0.5]];
    let paramss: Vec<ENNParams> = vec![];

    let result = model.batch_posterior(&query.view(), &paramss, &flags);
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("paramss must be non-empty")
    );
}

#[test]
fn neighbor_data() {
    let model = create_test_model();
    let params = ENNParams::new(2, 1.0, 0.1).unwrap();
    let query = array![[0.5, 0.5]];

    let result = get_data(&model, &query.view(), &params, false, true);
    assert!(result.is_ok());
    assert!(result.unwrap().is_some());
}

#[test]
fn weighted_shape() {
    let model = create_test_model();
    let dist2s = array![[0.1, 0.2]];
    let y_neighbors = array![[0.0], [1.0]];
    let params = ENNParams::new(2, 1.0, 0.1).unwrap();

    let result = compute_impl(
        &dist2s.view(),
        &y_neighbors.view(),
        None,
        &params,
        false,
        &model.output_scale().view(),
    );
    assert!(result.is_ok());

    let stats = result.unwrap();
    assert_eq!(stats.mu.shape(), &[1, 1]);
    assert_eq!(stats.se.shape(), &[1, 1]);
}

#[test]
fn empty_draw() {
    let model = create_test_model();
    let internals = empty_internals(&model, 3);
    let seeds = vec![1i64, 2];

    let result = draw_internals(&model, &internals, &seeds);
    assert!(result.is_ok());

    let draws = result.unwrap();
    assert_eq!(draws.shape(), &[2, 3, 1]);
}

#[test]
fn deterministic_draw() {
    let model = create_test_model();
    let params = ENNParams::new(2, 1.0, 0.1).unwrap();
    let flags = PosteriorFlags::new();
    let query = array![[0.5, 0.5]];

    let internals = compute_internals(&model, &query.view(), &params, &flags).unwrap();
    let seeds = vec![1i64, 2];

    let result = draw_internals(&model, &internals, &seeds);
    assert!(result.is_ok());

    let draws = result.unwrap();
    assert_eq!(draws.shape(), &[2, 1, 1]);
    let one = draw_internals(&model, &internals, &[7i64]).unwrap();
    assert!((one[[0, 0, 0]] - 0.223_806_179_572_216_43).abs() < 1e-12);
}

#[test]
fn shared_batch() {
    let model = create_test_model();
    let params1 = ENNParams::new(2, 1.0, 0.1).unwrap();
    let params2 = ENNParams::new(2, 2.0, 0.2).unwrap();
    let paramss = vec![params1, params2];
    assert_fill(&model, paramss, |m, q, p, f, mu, se, se_epi, se_ale| {
        super::batch::shared_batch(m, q, p, f, mu, se, se_epi, se_ale)
    });
}

#[test]
fn separate_batch() {
    let model = create_test_model();
    let params1 = ENNParams::new(2, 1.0, 0.1).unwrap();
    let params2 = ENNParams::new(3, 2.0, 0.2).unwrap(); // Different k values
    let paramss = vec![params1, params2];
    assert_fill(&model, paramss, |m, q, p, f, mu, se, se_epi, se_ale| {
        super::batch::separate_batch(m, q, p, f, mu, se, se_epi, se_ale)
    });
}

#[test]
fn variance_floor() {
    use crate::error::EPS_VAR;

    let y_scale = 0.5;
    let (se, se_epi, se_ale) = se_components(EPS_VAR / 2.0, EPS_VAR / 3.0, y_scale);
    let expected_se = EPS_VAR.sqrt() * y_scale;
    assert!((se - expected_se).abs() < 1e-15);
    assert!((se_epi - expected_se).abs() < 1e-15);
    assert_eq!(se_ale, 0.0);

    let (se, se_epi, se_ale) = se_components(EPS_VAR / 4.0, EPS_VAR, y_scale);
    let sum = EPS_VAR / 4.0 + EPS_VAR;
    assert!((se - sum.sqrt() * y_scale).abs() < 1e-15);
    assert!((se_epi - (EPS_VAR / 4.0).sqrt() * y_scale).abs() < 1e-15);
    assert!((se_ale - EPS_VAR.sqrt() * y_scale).abs() < 1e-15);
    let hypot = (se_epi * se_epi + se_ale * se_ale).sqrt();
    assert!((hypot - se).abs() < 1e-15);

    let (se, se_epi, se_ale) = se_components(1e-3, 0.5, y_scale);
    assert!((se - (1e-3_f64 + 0.5_f64).sqrt() * y_scale).abs() < 1e-15);
    assert!((se_epi - 1e-3f64.sqrt() * y_scale).abs() < 1e-15);
    assert!((se_ale - 0.5f64.sqrt() * y_scale).abs() < 1e-15);
}

#[test]
fn aleatoric_components() {
    let model = create_test_model();
    let dist2s = array![[0.1, 0.2]];
    let y_neighbors = array![[0.0], [1.0]];
    let params = ENNParams::new(2, 1.0, 0.1).unwrap();

    let stats = compute_impl(
        &dist2s.view(),
        &y_neighbors.view(),
        None,
        &params,
        true,
        &model.output_scale().view(),
    )
    .unwrap();

    let se = stats.se[[0, 0]];
    let se_epi = stats.se_epi[[0, 0]];
    let se_ale = stats.se_ale[[0, 0]];
    assert!(se > 0.0);
    assert!(se_epi > 0.0);
    assert!(se_ale > 0.0);
    let hypot = (se_epi * se_epi + se_ale * se_ale).sqrt();
    assert!((hypot - se).abs() < 1e-12);
}

#[test]
fn cow_append() {
    use crate::IndexDriver;
    use crate::model::ENN;
    use crate::params::{ENNParams, PosteriorFlags};
    use crate::traits::PosteriorComputation;

    let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let train_y = array![[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]];
    let m1 = ENN::new(train_x, train_y, None, false, IndexDriver::Exact).unwrap();
    let st = baux::semantics::stiefel::Stiefel::new(vec![1.0, 0.0], 2, 1).unwrap();
    let aff = baux::semantics::affine::Affine::new(vec![0.5, -0.5], vec![2.0, 1.0], vec![1.5, 0.5])
        .unwrap();
    let m1 = m1.with_stiefel(st).unwrap().with_affine(aff).unwrap();
    assert_eq!(m1.stiefel().unwrap().count(), 3);

    let m2 = m1
        .append_cow(&array![[1.0, 1.0]].view(), &array![[4.0, 8.0]].view(), None)
        .unwrap();
    assert_eq!(m1.len(), 3);
    assert_eq!(m2.len(), 4);
    assert_eq!(m1.stiefel().unwrap().count(), 3);
    assert_eq!(m2.stiefel().unwrap().count(), 4);

    let params = ENNParams::new(2, 1.0, 0.1).unwrap();
    let flags = PosteriorFlags::new();
    let q = array![[1.0, 1.0]];
    let p1 = m1.posterior(&q.view(), &params, &flags).unwrap();
    let p2 = m2.posterior(&q.view(), &params, &flags).unwrap();
    assert_eq!(p1.mu.shape(), &[1, 2]);
    assert_eq!(p2.mu.shape(), &[1, 2]);
    assert!((p1.mu[[0, 0]] - p2.mu[[0, 0]]).abs() > 1e-6);
}
