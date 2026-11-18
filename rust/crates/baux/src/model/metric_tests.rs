use super::*;
use crate::backend::EnnStorage;
use ndarray::array;
use tempfile::TempDir;

#[test]
fn disk_metric() {
    let dir = TempDir::new().unwrap();
    let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0]];
    let y = array![[0.0], [1.0], [2.0], [3.0]];
    let model = ENN::new_storage(
        x.clone(),
        y,
        None,
        false,
        IndexDriver::BpAnnDisk,
        EnnStorage::Disk,
        Some(dir.path().to_path_buf()),
    )
    .unwrap();
    model
        .neighbors(&array![[0.2, 0.7]].view(), 4, false)
        .unwrap(); // Warm the unscaled flat cache.
    let model = model.learn_metric(vec![], 719).unwrap();
    let model = model.metric_weights(&[1.2, 0.8]).unwrap();
    let model = model.metric_weights(&[9.0, 0.25]).unwrap();
    let model = model.metric_weights(&[4.0, 0.25]).unwrap();
    let query = array![[0.2, 0.7]];
    let (distances, ids) = model
        .index_access()
        .nearest_neighbors(&query.view(), 4, false)
        .unwrap();
    for j in 0..4 {
        let id = ids[[0, j]] as usize;
        let expected = 4.0 * (query[[0, 0]] - x[[id, 0]]).powi(2)
            + 0.25 * (query[[0, 1]] - x[[id, 1]]).powi(2);
        assert!((distances[[0, j]] - expected).abs() < 1e-5);
    }
    let model = model
        .add(&array![[3.0, 2.0]].view(), &array![[4.0]].view(), None)
        .unwrap();
    assert_eq!(model.x_scale(), array![[0.5, 2.0]]); // Appending cannot overwrite the learned metric with input std.
    let snapshot = model.diagonal_metric().unwrap();
    assert_eq!(snapshot.num_seen, 5);
    assert!(snapshot.counters.num_rescales > 0 && snapshot.counters.num_rebuilds > 0);
    let model = model.persist_index().unwrap();
    drop(model);
    // Reopening without AUTO must rebuild unit geometry, not reuse scaled
    // pages.
    let reopened = ENN::new_empty(
        2,
        1,
        IndexDriver::BpAnnDisk,
        EnnStorage::Disk,
        Some(dir.path().to_path_buf()),
        None,
    )
    .unwrap();
    assert_eq!(reopened.len(), 5);
    assert_eq!(reopened.x_scale(), array![[1.0, 1.0]]);
    assert!(reopened.diagonal_metric().is_none());
    let (d, ids) = reopened
        .index_access()
        .nearest_neighbors(&query.view(), 5, false)
        .unwrap();
    for j in 0..5 {
        let row = reopened.rows().row_x(ids[[0, j]] as usize).unwrap();
        let expected = (query[[0, 0]] - row[0]).powi(2) + (query[[0, 1]] - row[1]).powi(2);
        assert!((d[[0, j]] - expected).abs() < 1e-5);
    }
}

#[test]
fn metric_rejection() {
    let model = ENN::new_empty(2, 1, IndexDriver::Exact, EnnStorage::InMemory, None, None).unwrap();
    assert!(model.clone().learn_metric(vec![], 719).is_err());
    let dir = TempDir::new().unwrap();
    let model = ENN::new_empty(
        2,
        1,
        IndexDriver::BpAnnDisk,
        EnnStorage::Disk,
        Some(dir.path().to_path_buf()),
        None,
    )
    .unwrap();
    assert!(model.clone().learn_metric(vec![vec![2]], 719).is_err());
    let model = model.learn_metric(vec![], 719).unwrap();
    assert!(model.clone().metric_weights(&[1.0, 0.0]).is_err());
    assert!(
        model
            .clone()
            .add(&array![[f64::NAN, 0.0]].view(), &array![[1.0]].view(), None)
            .is_err()
    );
    assert_eq!(model.len(), 0);
    assert_eq!(model.diagonal_metric().unwrap().num_seen, 0);
}

#[test]
fn disk_moments() {
    let dir = TempDir::new().unwrap();
    let x = array![[0.0, 0.0], [2.0, 20.0]];
    let y = array![[0.0], [1.0]];
    let model = ENN::new_storage(
        x,
        y,
        None,
        true,
        IndexDriver::BpAnnDisk,
        EnnStorage::Disk,
        Some(dir.path().to_path_buf()),
    )
    .unwrap();
    assert!((model.x_scale()[[0, 0]] - 1.0).abs() < 1e-9);
    assert!((model.x_scale()[[0, 1]] - 10.0).abs() < 1e-9);
    let model = model
        .add(
            &array![[0.0, 0.0], [2.0, 200.0]].view(),
            &array![[2.0], [3.0]].view(),
            None,
        )
        .unwrap();
    assert!(model.x_scale()[[0, 1]] > 50.0);
}

#[test]
fn unscaled_adds() {
    let dir = TempDir::new().unwrap();
    let x = array![[0.0, 0.0], [2.0, 20.0]];
    let y = array![[0.0], [1.0]];
    let model = ENN::new_storage(
        x,
        y,
        None,
        true,
        IndexDriver::BpAnnDisk,
        EnnStorage::Disk,
        Some(dir.path().to_path_buf()),
    )
    .unwrap();
    let model = model.set_unscaled(vec![1]).unwrap();
    assert!((model.x_scale()[[0, 1]] - 1.0).abs() < 1e-9);
    let model = model
        .add(&array![[4.0, 400.0]].view(), &array![[2.0]].view(), None)
        .unwrap();
    assert!((model.x_scale()[[0, 1]] - 1.0).abs() < 1e-9);
    assert!(model.x_scale()[[0, 0]] > 1.0);
}
