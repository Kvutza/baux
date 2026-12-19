use ndarray::{Array1, Array2, ArrayView2, Axis};

pub use crate::error::IndexError;
use crate::knn::KnnBackend;
pub use crate::knn::driver::{IndexDriver, IndexKind, disk_driver};
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
use crate::knn::{CudaParam, KnnBatch, KnnPosterior};

use std::sync::Arc;

#[derive(Clone)]
pub struct Index {
    pub(crate) inner: Arc<KnnBackend>,
    num_dim: usize,
    x_scale: Arc<Array1<f64>>,
    scale_x: bool,
    driver: IndexDriver,
}

pub type ENNIndex = Index;

impl Index {
    pub fn new(
        train_x_scaled: Array2<f64>,
        num_dim: usize,
        x_scale: Array1<f64>,
        scale_x: bool,
        driver: IndexDriver,
    ) -> Result<Self, IndexError> {
        let inner = Arc::new(KnnBackend::new(num_dim, driver, &train_x_scaled.view())?);
        Ok(Self {
            inner,
            num_dim,
            x_scale: Arc::new(x_scale),
            scale_x,
            driver,
        })
    }

    pub(crate) fn from_log(
        rows: crate::scratch::ImLog,
        num_dim: usize,
        x_scale: Array1<f64>,
        scale_x: bool,
    ) -> Self {
        Self {
            inner: Arc::new(KnnBackend::exact_log(num_dim, rows)),
            num_dim,
            x_scale: Arc::new(x_scale),
            scale_x,
            driver: IndexDriver::Exact,
        }
    }

    pub(crate) fn is_shared(&self) -> bool {
        self.inner.is_shared()
    }

    pub(crate) fn shared_log(&self) -> Option<&crate::scratch::ImLog> {
        self.inner.shared_log()
    }

    pub(crate) fn push_shared(
        &mut self,
        x: &ArrayView2<f64>,
    ) -> Result<usize, crate::error::ENNError> {
        if x.ncols() != self.num_dim {
            return Err(crate::error::ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_dim],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        let KnnBackend::Exact(exact) = Arc::make_mut(&mut self.inner) else {
            unreachable!("push_shared requires shared exact backend");
        };
        let rows = std::mem::take(&mut exact.rows);
        exact.rows = rows.push_rows(x)?;
        Ok(exact.rows.nrows())
    }

    pub(crate) fn sync_scale(&mut self, scale_x: bool, x_scale: &Array1<f64>) {
        self.scale_x = scale_x;
        if *self.x_scale != *x_scale {
            Arc::make_mut(&mut self.x_scale).assign(x_scale);
        }
    }

    pub(crate) fn scale_ref(&self) -> &Array1<f64> {
        &self.x_scale
    }

    pub(crate) fn scales_x(&self) -> bool {
        self.scale_x
    }

    pub(crate) fn with_scaling(mut self, scale_x: bool) -> Self {
        self.scale_x = scale_x;
        self
    }

    pub fn driver(&self) -> IndexDriver {
        self.driver
    }

    pub const fn kind(&self) -> IndexKind {
        self.driver.kind()
    }

    pub const fn device(&self) -> crate::Device {
        self.driver.device()
    }

    pub fn num_dim(&self) -> usize {
        self.num_dim
    }

    pub fn rebuild_scaled(
        self,
        train_x_scaled: Array2<f64>,
        x_scale: Array1<f64>,
    ) -> Result<Self, IndexError> {
        let inner = match Arc::try_unwrap(self.inner) {
            Ok(backend) => Arc::new(backend.rebuild(&train_x_scaled.view())?),
            Err(_) => Arc::new(KnnBackend::new(
                self.num_dim,
                self.driver,
                &train_x_scaled.view(),
            )?),
        };
        Ok(Self {
            inner,
            num_dim: self.num_dim,
            x_scale: Arc::new(x_scale),
            scale_x: self.scale_x,
            driver: self.driver,
        })
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add(self, x: &ArrayView2<f64>) -> Result<Self, IndexError> {
        if x.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: x.ncols(),
            });
        }
        let start_key = self.len() as u64;
        let x_scaled_holder;
        let x_view = if self.scale_x {
            x_scaled_holder = x / &self.x_scale.view().insert_axis(Axis(0));
            x_scaled_holder.view()
        } else {
            *x
        };
        let backend = Arc::try_unwrap(self.inner).unwrap_or_else(|arc| (*arc).clone());
        let new_backend = backend.add(&x_view, start_key)?;
        Ok(Self {
            inner: Arc::new(new_backend),
            num_dim: self.num_dim,
            x_scale: self.x_scale,
            scale_x: self.scale_x,
            driver: self.driver,
        })
    }

    pub fn search(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        if search_k <= 0 {
            return Err(IndexError::InvalidParameter(format!(
                "search_k must be > 0, got {search_k}"
            )));
        }
        if x.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: x.ncols(),
            });
        }

        let n_train = self.inner.len();
        let n_query = x.nrows();
        let search_k = search_k as usize;

        let (mut dist2s, mut indices) = if n_train == 0 {
            (
                Array2::from_elem((n_query, search_k), f64::INFINITY),
                Array2::from_elem((n_query, search_k), -1i64),
            )
        } else {
            let k_eff = search_k.min(n_train);
            if self.inner.is_shared() {
                let sc = self
                    .scale_x
                    .then(|| self.x_scale.as_slice().expect("x_scale contiguous"));
                self.inner.search_unscaled(x, sc, k_eff, search_k)?
            } else if self.scale_x {
                let x_scaled = x / &self.x_scale.view().insert_axis(Axis(0));
                self.inner.search(&x_scaled.view(), k_eff, search_k)?
            } else {
                self.inner.search(x, k_eff, search_k)?
            }
        };

        if exclude_nearest {
            let nc = dist2s.ncols();
            if nc <= 1 {
                dist2s = Array2::zeros((n_query, nc.saturating_sub(1)));
                indices = Array2::zeros((n_query, nc.saturating_sub(1)));
            } else {
                dist2s = dist2s
                    .slice_axis(Axis(1), ndarray::Slice::from(1..))
                    .to_owned();
                indices = indices
                    .slice_axis(Axis(1), ndarray::Slice::from(1..))
                    .to_owned();
            }
        }

        Ok((dist2s, indices))
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_posterior(
        &self,
        x: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        scales: &ndarray::ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
    ) -> Result<KnnPosterior, IndexError> {
        if x.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: x.ncols(),
            });
        }
        if self.scale_x {
            let x_scaled = x / &self.x_scale.view().insert_axis(Axis(0));
            self.inner.cuda_posterior(
                &x_scaled.view(),
                outcomes,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
            )
        } else {
            self.inner.cuda_posterior(
                x,
                outcomes,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
            )
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_weighted(
        &self,
        x: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ndarray::ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        observation_noise: bool,
    ) -> Result<crate::draw::DrawInternals, IndexError> {
        if x.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: x.ncols(),
            });
        }
        if self.scale_x {
            let x_scaled = x / &self.x_scale.view().insert_axis(Axis(0));
            self.inner.cuda_weighted(
                &x_scaled.view(),
                outcomes,
                variances,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
                observation_noise,
            )
        } else {
            self.inner.cuda_weighted(
                x,
                outcomes,
                variances,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
                observation_noise,
            )
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_batch(
        &self,
        x: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ndarray::ArrayView1<f64>,
        input_k: usize,
        skip: usize,
        values: &[CudaParam],
        observation_noise: bool,
    ) -> Result<KnnBatch, IndexError> {
        if x.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: x.ncols(),
            });
        }
        if self.scale_x {
            let x_scaled = x / &self.x_scale.view().insert_axis(Axis(0));
            self.inner.cuda_batch(
                &x_scaled.view(),
                outcomes,
                variances,
                scales,
                input_k,
                skip,
                values,
                observation_noise,
            )
        } else {
            self.inner.cuda_batch(
                x,
                outcomes,
                variances,
                scales,
                input_k,
                skip,
                values,
                observation_noise,
            )
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_draws(
        &self,
        x: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ndarray::ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        observation_noise: bool,
        seeds: &[i64],
    ) -> Result<(ndarray::Array3<f64>, Vec<Vec<usize>>), IndexError> {
        if x.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: x.ncols(),
            });
        }
        if self.scale_x {
            let x_scaled = x / &self.x_scale.view().insert_axis(Axis(0));
            self.inner.cuda_draws(
                &x_scaled.view(),
                outcomes,
                variances,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
                observation_noise,
                seeds,
            )
        } else {
            self.inner.cuda_draws(
                x,
                outcomes,
                variances,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
                observation_noise,
                seeds,
            )
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_conditional(
        &self,
        x: &ArrayView2<f64>,
        x_whatif: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ndarray::ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        observation_noise: bool,
    ) -> Result<crate::draw::DrawInternals, IndexError> {
        if x.ncols() != self.num_dim || x_whatif.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: x.ncols().max(x_whatif.ncols()),
            });
        }
        if self.scale_x {
            let (x_scaled, whatif_scaled): (Array2<f64>, Array2<f64>) = (
                x / &self.x_scale.view().insert_axis(Axis(0)),
                x_whatif / &self.x_scale.view().insert_axis(Axis(0)),
            );
            self.inner.cuda_conditional(
                &x_scaled.view(),
                &whatif_scaled.view(),
                outcomes,
                variances,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
                observation_noise,
            )
        } else {
            self.inner.cuda_conditional(
                x,
                x_whatif,
                outcomes,
                variances,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
                observation_noise,
            )
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn condition_draws(
        &self,
        x: &ArrayView2<f64>,
        x_whatif: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ndarray::ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        observation_noise: bool,
        seeds: &[i64],
    ) -> Result<(ndarray::Array3<f64>, Vec<Vec<usize>>), IndexError> {
        if x.ncols() != self.num_dim || x_whatif.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: x.ncols().max(x_whatif.ncols()),
            });
        }
        if self.scale_x {
            let (x_scaled, whatif_scaled): (Array2<f64>, Array2<f64>) = (
                x / &self.x_scale.view().insert_axis(Axis(0)),
                x_whatif / &self.x_scale.view().insert_axis(Axis(0)),
            );
            self.inner.condition_draws(
                &x_scaled.view(),
                &whatif_scaled.view(),
                outcomes,
                variances,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
                observation_noise,
                seeds,
            )
        } else {
            self.inner.condition_draws(
                x,
                x_whatif,
                outcomes,
                variances,
                scales,
                input_k,
                used_k,
                skip,
                epistemic_scale,
                aleatoric_scale,
                observation_noise,
                seeds,
            )
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Approximate RAM used by the KNN index (not on-disk checkpoint size).
    pub fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use ndarray::array;

    fn index_unit(train_x: Array2<f64>, driver: IndexDriver) -> ENNIndex {
        let x_scale = array![1.0, 1.0];
        ENNIndex::new(train_x, 2, x_scale, false, driver).unwrap()
    }

    fn run_regression(make: fn(Array2<f64>) -> ENNIndex) {
        let n = 10usize;
        let train_x = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                i as f64
            } else {
                (i * 13) as f64 % 5.0
            }
        });
        let index = make(train_x);
        let query = array![[0.25_f64, 0.25]];
        let k = n as i32;
        let (_dist2s, indices) = index.search(&query.view(), k, false).unwrap();
        assert_eq!(indices.ncols(), n);
        for j in 0..n {
            let id = indices[[0, j]];
            assert!(id >= 0 && (id as usize) < n, "invalid id={id} at j={j}");
        }
    }

    #[test]
    fn test_indexcreation() {
        let train_x = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let index = index_unit(train_x, IndexDriver::Exact);
        assert_eq!(index.len(), 3);
        assert!(!index.is_empty());
    }

    #[test]
    fn test_indexsearch() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let index = index_unit(train_x, IndexDriver::Exact);
        let query = array![[0.0, 0.0]];
        let (dist2s, indices) = index.search(&query.view(), 2, false).unwrap();
        assert_eq!(indices[[0, 0]], 0);
        assert!(dist2s[[0, 0]] < 1e-6);
        assert!(dist2s[[0, 1]] > 0.0);
    }

    #[test]
    fn test_003() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let index = index_unit(train_x, IndexDriver::Exact);
        let query = array![[0.0, 0.0]];
        let (dist2s, indices) = index.search(&query.view(), 2, true).unwrap();
        assert_eq!(dist2s.ncols(), 1);
        assert_ne!(indices[[0, 0]], 0);
    }

    #[test]
    fn test_indexadd() {
        let index = index_unit(array![[0.0, 0.0]], IndexDriver::Exact);
        let index = index.add(&array![[1.0, 1.0]].view()).unwrap();
        assert_eq!(index.len(), 2);
    }

    #[test]
    fn test_invalidsearchk() {
        let index = index_unit(array![[0.0, 0.0]], IndexDriver::Exact);
        let result = index.search(&array![[0.0, 0.0]].view(), 0, false);
        assert!(matches!(result, Err(IndexError::InvalidParameter(_))));
    }

    #[test]
    fn test_invaliddimensions() {
        let index = index_unit(array![[0.0, 0.0]], IndexDriver::Exact);
        let result = index.search(&array![[0.0, 0.0, 0.0]].view(), 1, false);
        assert!(matches!(
            result,
            Err(IndexError::InvalidShape {
                expected: 2,
                got: 3
            })
        ));
    }

    #[test]
    fn test_007() {
        run_regression(|train_x| index_unit(train_x, IndexDriver::Exact));
    }

    #[cfg(any(feature = "usearch", feature = "usearch-native"))]
    #[test]
    fn test_008() {
        let index = index_unit(
            array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            IndexDriver::USearch,
        );
        let index = index.add(&array![[0.1, 0.1]].view()).unwrap();
        let (distances, indices) = index
            .search(&array![[0.09, 0.09]].view(), 2, false)
            .unwrap();
        assert_eq!(indices[[0, 0]], 3);
        assert!(distances[[0, 0]] < distances[[0, 1]]);
    }

    #[test]
    fn helpers_preserve() {
        use crate::knn::exact::{flatten_f32, pad_k, unpack_search};
        let rows = array![[1.0, 2.0], [3.0, 4.0]];
        let f32v = flatten_f32(&rows.view());
        assert_eq!(f32v.len(), 4);
        let (d, _i) = pad_k(array![[1.0, 2.0]], array![[0i64, 1]], 3);
        assert_eq!(d.ncols(), 3);
        let (d2, i2) = unpack_search(1, 2, &[0.5f32, 1.5], &[0, 1]);
        assert_eq!(d2.shape(), &[1, 2]);
        assert_eq!(i2.shape(), &[1, 2]);
    }

    #[test]
    fn test_scaledsearch() {
        let x_scale = array![2.0, 2.0];
        let index = ENNIndex::new(
            array![[0.0, 0.0], [1.0, 1.0]],
            2,
            x_scale,
            true,
            IndexDriver::Exact,
        )
        .unwrap();
        let query = array![[2.0, 2.0]];
        let (dist2s, indices) = index.search(&query.view(), 1, false).unwrap();
        assert_eq!(indices[[0, 0]], 1);
        assert!(dist2s[[0, 0]] < 0.0001);
    }

    #[test]
    fn index_memory() {
        let train_x = array![[0.0, 0.0], [1.0, 1.0]];
        let index = ENNIndex::new(train_x, 2, array![1.0, 1.0], false, IndexDriver::Exact).unwrap();
        assert_eq!(index.driver(), IndexDriver::Exact);
        let index = index
            .rebuild_scaled(array![[0.0, 0.0], [1.0, 1.0]], array![1.0, 1.0])
            .unwrap();
        assert!(index.memory_bytes() > 0);
    }

    #[test]
    fn test_emptysearch() {
        let empty = Array2::<f64>::zeros((0, 2));
        let query = array![[1.0, 2.0], [-0.5, 0.25]];
        let idx = index_unit(empty.clone(), IndexDriver::Exact);
        let (d, ids) = idx.search(&query.view(), 3, false).unwrap();
        assert_eq!(d.shape(), &[2, 3]);
        assert!(d.iter().all(|v| v.is_infinite() && v.is_sign_positive()));
        assert!(ids.iter().all(|&id| id == -1));
        let (d_ex, ids_ex) = idx.search(&query.view(), 3, true).unwrap();
        assert_eq!(d_ex.shape(), &[2, 2]);
        assert!(ids_ex.iter().all(|&id| id == -1));

        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let midx = index_unit(empty, IndexDriver::Metal);
            let (md, mids) = midx.search(&query.view(), 3, false).unwrap();
            assert_eq!(md.shape(), &[2, 3]);
            assert!(md.iter().all(|v| v.is_infinite() && v.is_sign_positive()));
            assert!(mids.iter().all(|&id| id == -1));
        }
    }
}
