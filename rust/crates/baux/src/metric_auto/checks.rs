use super::*;

#[test]
fn upstream_rng() {
    let mut rows = RowReservoir::new(4, 1, 1, 719).unwrap();
    for i in 0..20 {
        rows = rows.push_row(&[i as f64], &[-(i as f64)]);
    }
    // NumPy Generator(PCG64(719)), Algorithm R, capacity 4.
    assert_eq!(rows.x(), [6.0, 15.0, 4.0, 18.0]);
    assert_eq!(rows.y(), [-6.0, -15.0, -4.0, -18.0]);
    assert_eq!(rows.num_seen(), 20);
    let mut rng = crate::metric_rng::MetricRng::from_seed(719);
    let got = [5, 6, 7, 1 << 32, (1 << 32) + 3, 1 << 48, 17].map(|high| {
        let (next, val) = rng.step_high(high);
        rng = next;
        val
    });
    assert_eq!(got, [2, 4, 0, 1822184769, 2849654795, 112494928035177, 13]);
}

#[test]
fn metric_validation() {
    assert!(AutoMetric::new(2, 1, vec![vec![0], vec![0]], 719).is_err());
    assert!(AutoMetric::new(2, 1, vec![vec![]], 719).is_err());
    assert!(auto_weights(&[], 100, 2, &[], 1, 10, &[]).is_err());
    let metric = AutoMetric::new(2, 1, vec![], 719).unwrap();
    assert!(
        metric
            .clone()
            .configure(Some(f64::NAN), None, None, None)
            .is_err()
    );
    assert!(metric.clone().observe(&[f64::NAN, 0.0], &[1.0], 1).is_err());
    assert_eq!(metric.num_seen(), 0);
    for gain in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
        assert!(!accept_gain(gain));
    }
    assert!(accept_gain(1e-12));
}

#[test]
fn tied_weights() {
    let n = 128;
    let x = (0..n)
        .flat_map(|i| {
            [
                (i % 2) as f64,
                (1 - i % 2) as f64,
                (i * 17 % 97) as f64 / 97.0,
            ]
        })
        .collect::<Vec<_>>();
    let y = (0..n).map(|i| (i % 2) as f64).collect::<Vec<_>>();
    let w = dependence_weights(&x, n, 3, &y, 1, &[vec![0, 1]], 1e-6).unwrap();
    assert_eq!(w[0], w[1]);
    assert!(w[0] > w[2] && w.iter().all(|v| v.is_finite() && *v > 0.0));
    let (w, gain) = auto_weights(&x, n, 3, &y, 1, 10, &[vec![0, 1]]).unwrap();
    assert!(gain > 0.0 && w[0] == w[1]);
    let metric = AutoMetric::new(3, 1, vec![vec![0, 1]], 719).unwrap();
    let (metric, update) = metric.observe(&x, &y, n).unwrap();
    assert!(update.is_some());
    assert!(metric.diagonal_metric().uses_learned);
    assert_eq!(metric.diagonal_metric().counters.num_refits, 1);
    // The next scheduled refit is at ceil(1.5*128)=192 seen rows.
    let (metric, _) = metric.observe(&x[..3], &y[..1], 1).unwrap();
    assert_eq!(metric.diagonal_metric().counters.num_refits, 1);
}

#[test]
fn gate_fallback() {
    let n = 128;
    let x = (0..n)
        .flat_map(|i| [i as f64 / 128.0, (i * 17 % 97) as f64 / 97.0])
        .collect::<Vec<_>>();
    let y = vec![1.0; n];
    let metric = AutoMetric::new(2, 1, vec![], 719).unwrap();
    let (metric, _) = metric.observe(&x[..2 * 99], &y[..99], 99).unwrap();
    assert_eq!(metric.diagonal_metric().counters.num_refits, 0);
    let (metric, _) = metric.observe(&x[2 * 99..], &y[99..], n - 99).unwrap();
    assert_eq!(metric.diagonal_metric().weights, [1.0, 1.0]);
    assert!(!metric.diagonal_metric().uses_learned);
}

#[test]
fn consumed_flow() {
    let n = 128;
    let x = (0..n)
        .flat_map(|i| {
            [
                (i % 2) as f64,
                (1 - i % 2) as f64,
                (i * 17 % 97) as f64 / 97.0,
            ]
        })
        .collect::<Vec<_>>();
    let y = (0..n).map(|i| (i % 2) as f64).collect::<Vec<_>>();

    let metric = AutoMetric::new(3, 1, vec![vec![0, 1]], 719).unwrap();
    let (metric, update) = metric.observe(&x, &y, n).unwrap();
    assert!(update.is_some());
    assert!(metric.diagonal_metric().uses_learned);
    assert_eq!(metric.diagonal_metric().counters.num_refits, 1);

    // Test clone and isolated mutations
    let metric_fork = metric.clone();
    let (metric, _) = metric.set_weights(&[2.0, 2.0, 0.5]).unwrap();
    assert_eq!(metric.weights(), &[2.0, 2.0, 0.5]);
    assert_ne!(metric_fork.weights(), &[2.0, 2.0, 0.5]);
}

#[test]
fn consumed_enn() {
    let dir = tempfile::TempDir::new().unwrap();
    let x = ndarray::array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0]];
    let y = ndarray::array![[0.0], [1.0], [2.0], [3.0]];
    let tuning = crate::BpannTuning::default();
    let model = crate::ENN::new_storage(
        x.clone(),
        y,
        None,
        false,
        crate::IndexDriver::BpAnnDisk,
        crate::EnnStorage::Disk,
        Some(dir.path().to_path_buf()),
    )
    .unwrap();
    let model = model
        .with_thresholds(tuning.soft_threshold, tuning.hard_threshold)
        .unwrap();
    let model = model.learn_metric(vec![], 719).unwrap();
    let model = model.metric_weights(&[4.0, 0.25]).unwrap();
    let model = model
        .add(
            &ndarray::array![[3.0, 2.0]].view(),
            &ndarray::array![[4.0]].view(),
            None,
        )
        .unwrap();
    assert_eq!(model.x_scale(), ndarray::array![[0.5, 2.0]]);
    let snapshot = model.diagonal_metric().unwrap();
    assert_eq!(snapshot.num_seen, 5);
}
