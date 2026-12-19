#[cfg(all(feature = "usearch", feature = "usearch-native"))]
compile_error!("features \"usearch\" and \"usearch-native\" are mutually exclusive");

use std::sync::Arc;

use ndarray::{Array2, ArrayView1, ArrayView2};

use super::exact::pad_k;
use crate::error::IndexError;

fn usearch_error(error: impl std::fmt::Display) -> IndexError {
    IndexError::InvalidParameter(error.to_string())
}

fn squared_l2(left: ArrayView1<'_, f64>, right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| {
            let delta = left - right;
            delta * delta
        })
        .sum()
}

fn rerank(
    query: ArrayView1<'_, f64>,
    keys: &[u64],
    rows: &[f64],
    num_dim: usize,
    k: usize,
) -> Result<Vec<(f64, i64)>, IndexError> {
    let mut neighbors = Vec::with_capacity(keys.len());
    for &key in keys {
        let row = usize::try_from(key)
            .ok()
            .and_then(|key| key.checked_mul(num_dim))
            .and_then(|start| start.checked_add(num_dim).map(|end| (start, end)))
            .and_then(|(start, end)| rows.get(start..end))
            .ok_or_else(|| {
                IndexError::InvalidParameter(format!("USearch returned unknown key {key}"))
            })?;
        neighbors.push((squared_l2(query, row), key as i64));
    }
    neighbors.sort_unstable_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
    });
    neighbors.truncate(k);
    Ok(neighbors)
}

#[cfg(feature = "usearch")]
mod binding {
    use super::{IndexError, usearch_error};
    use usearch::{Index, IndexOptions, MetricKind, ScalarKind, new_index};

    pub(super) struct BackendIndex {
        index: Index,
    }

    impl BackendIndex {
        pub(super) fn new(num_dim: usize) -> Result<Self, IndexError> {
            let options = IndexOptions {
                dimensions: num_dim,
                metric: MetricKind::L2sq,
                quantization: ScalarKind::F32,
                connectivity: 0,
                expansion_add: 0,
                expansion_search: 0,
                multi: false,
            };
            let index = new_index(&options).map_err(usearch_error)?;
            Ok(Self { index })
        }

        pub(super) fn reserve(&mut self, capacity: usize) -> Result<(), IndexError> {
            self.index.reserve(capacity).map_err(usearch_error)
        }

        pub(super) fn add(&mut self, key: u64, vector: &[f32]) -> Result<(), IndexError> {
            self.index.add(key, vector).map_err(usearch_error)
        }

        pub(super) fn search(
            &self,
            query: &[f32],
            wanted: usize,
            exact: bool,
        ) -> Result<Vec<u64>, IndexError> {
            let matches = if exact {
                self.index.exact_search(query, wanted)
            } else {
                self.index.search(query, wanted)
            }
            .map_err(usearch_error)?;
            Ok(matches.keys)
        }

        pub(super) fn expansion_search(&self) -> usize {
            self.index.expansion_search()
        }

        pub(super) fn memory_bytes(&self) -> usize {
            self.index.memory_usage()
        }
    }
}

#[cfg(feature = "usearch-native")]
#[path = "usearch/ffi.rs"]
mod binding;

#[cfg(feature = "usearch")]
use binding::BackendIndex;
#[cfg(feature = "usearch-native")]
use binding::BackendIndex;

struct USearchInner {
    index: std::sync::Mutex<BackendIndex>,
    rows: Vec<f64>,
    num_dim: usize,
}

impl USearchInner {
    fn new(num_dim: usize) -> Result<Self, IndexError> {
        let index = BackendIndex::new(num_dim)?;
        Ok(Self {
            index: std::sync::Mutex::new(index),
            rows: Vec::new(),
            num_dim,
        })
    }

    fn from_existing(rows: &[f64], num_dim: usize) -> Result<Self, IndexError> {
        let mut index = BackendIndex::new(num_dim)?;
        let row_count = rows.len() / num_dim;
        index.reserve(row_count).map_err(usearch_error)?;
        for (i, chunk) in rows.chunks_exact(num_dim).enumerate() {
            let vector: Vec<f32> = chunk.iter().map(|v| *v as f32).collect();
            index.add(i as u64, &vector).map_err(usearch_error)?;
        }
        Ok(Self {
            index: std::sync::Mutex::new(index),
            rows: rows.to_vec(),
            num_dim,
        })
    }

    fn add_slice(
        &mut self,
        rows_scaled: &ArrayView2<f64>,
        start_key: u64,
    ) -> Result<(), IndexError> {
        if rows_scaled.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: rows_scaled.ncols(),
            });
        }
        if start_key != (self.rows.len() / self.num_dim) as u64 {
            return Err(IndexError::InvalidParameter(format!(
                "USearch keys must be contiguous: expected {}, got {start_key}",
                self.rows.len() / self.num_dim
            )));
        }
        if rows_scaled.is_empty() {
            return Ok(());
        }

        let index = self
            .index
            .get_mut()
            .map_err(|e| IndexError::InvalidParameter(e.to_string()))?;
        index
            .reserve((self.rows.len() / self.num_dim) + rows_scaled.nrows())
            .map_err(usearch_error)?;
        for (offset, row) in rows_scaled.rows().into_iter().enumerate() {
            let vector: Vec<f32> = row.iter().map(|value| *value as f32).collect();
            index
                .add(start_key + offset as u64, &vector)
                .map_err(usearch_error)?;
            self.rows.extend(row);
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct USearchBackend {
    inner: Arc<USearchInner>,
}

impl std::fmt::Debug for USearchBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("USearchBackend")
            .field("num_dim", &self.inner.num_dim)
            .field("len", &self.len())
            .finish()
    }
}

impl USearchBackend {
    pub(crate) fn new(num_dim: usize, train_scaled: &ArrayView2<f64>) -> Result<Self, IndexError> {
        if num_dim == 0 {
            return Err(IndexError::InvalidParameter(
                "USearch requires at least one dimension".to_string(),
            ));
        }
        let mut inner = USearchInner::new(num_dim)?;
        inner.add_slice(train_scaled, 0)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.inner.rows.len() / self.inner.num_dim
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let index_bytes = self.inner.index.lock().map_or(0, |idx| idx.memory_bytes());
        index_bytes.saturating_add(
            self.inner
                .rows
                .len()
                .saturating_mul(std::mem::size_of::<f64>()),
        )
    }

    pub fn rebuild(self, train_scaled: &ArrayView2<f64>) -> Result<Self, IndexError> {
        Self::new(self.inner.num_dim, train_scaled)
    }

    pub fn add(self, rows_scaled: &ArrayView2<f64>, start_key: u64) -> Result<Self, IndexError> {
        let mut inner = match Arc::try_unwrap(self.inner) {
            Ok(inner) => inner,
            Err(shared) => USearchInner::from_existing(&shared.rows, shared.num_dim)?,
        };
        inner.add_slice(rows_scaled, start_key)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    pub fn search(
        &self,
        queries_scaled: &ArrayView2<f64>,
        k_eff: usize,
        search_k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        if queries_scaled.ncols() != self.inner.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.inner.num_dim,
                got: queries_scaled.ncols(),
            });
        }

        if queries_scaled.nrows() == 0 || k_eff == 0 || self.len() == 0 {
            return Ok((
                Array2::from_elem((queries_scaled.nrows(), search_k), f64::INFINITY),
                Array2::from_elem((queries_scaled.nrows(), search_k), -1i64),
            ));
        }

        let mut distances = Array2::from_elem((queries_scaled.nrows(), k_eff), f64::INFINITY);
        let mut indices = Array2::from_elem((queries_scaled.nrows(), k_eff), -1i64);
        let shortlist_len = {
            let index = self
                .inner
                .index
                .lock()
                .map_err(|e| IndexError::InvalidParameter(e.to_string()))?;
            k_eff.max(index.expansion_search()).min(self.len())
        };
        let exact = shortlist_len == self.len();
        for (query_index, query) in queries_scaled.rows().into_iter().enumerate() {
            let query_f32: Vec<f32> = query.iter().map(|value| *value as f32).collect();
            let keys = {
                let index = self
                    .inner
                    .index
                    .lock()
                    .map_err(|e| IndexError::InvalidParameter(e.to_string()))?;
                index.search(&query_f32, shortlist_len, exact)?
            };
            let neighbors = rerank(query, &keys, &self.inner.rows, self.inner.num_dim, k_eff)?;
            if neighbors.len() != k_eff {
                return Err(IndexError::InvalidParameter(format!(
                    "USearch returned {} candidates for requested k={k_eff}",
                    neighbors.len()
                )));
            }
            for (column, (distance, key)) in neighbors.into_iter().enumerate() {
                distances[[query_index, column]] = distance;
                indices[[query_index, column]] = key;
            }
        }
        Ok(pad_k(distances, indices, search_k))
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn search_rows() {
        let train = array![[1.0 + 5.0e-8], [1.0 + 4.0e-8], [3.0]];
        let backend = USearchBackend::new(1, &train.view()).unwrap();
        let (distances, indices) = backend.search(&array![[0.0]].view(), 2, 2).unwrap();
        assert_eq!(indices.row(0).to_vec(), vec![1, 0]);
        assert!(distances[[0, 0]] < distances[[0, 1]]);
    }

    #[test]
    fn add_keys() {
        let train = array![[0.0, 0.0], [1.0, 0.0]];
        let mut backend = USearchBackend::new(2, &train.view()).unwrap();
        backend = backend.add(&array![[0.0, 1.0]].view(), 2).unwrap();
        assert_eq!(backend.len(), 3);
        let (_, indices) = backend.search(&array![[0.0, 0.9]].view(), 2, 2).unwrap();
        assert_eq!(indices[[0, 0]], 2);

        backend = backend.rebuild(&train.view()).unwrap();
        assert_eq!(backend.len(), 2);
    }

    #[test]
    fn rejects_keys() {
        let backend = USearchBackend::new(2, &array![[0.0, 0.0]].view()).unwrap();
        let error = backend.add(&array![[1.0, 1.0]].view(), 3).unwrap_err();
        assert!(error.to_string().contains("contiguous"));
    }
}
