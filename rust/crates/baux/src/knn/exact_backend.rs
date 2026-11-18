use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use baux::semantics::neighbor::simd::{simd_l2, simd_scaled};
use deser::{Deserialize, Serialize};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::error::IndexError;
use crate::scratch::{CHUNK_ROWS, ImLog};

/// Algorithmic structure used for nearest-neighbor lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[deser(rename_all = "snake_case")]
pub enum IndexKind {
    #[default]
    Exact,
    Hnsw,
    Tree,
    Cagra,
    Auto,
}

impl IndexKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Hnsw => "hnsw",
            Self::Tree => "tree",
            Self::Cagra => "cagra",
            Self::Auto => "auto",
        }
    }

    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "exact" | "flat" => Ok(Self::Exact),
            "hnsw" | "usearch" => Ok(Self::Hnsw),
            "tree" | "bpann" | "bpann_disk" | "bp_ann_disk" => Ok(Self::Tree),
            "cagra" | "cuvs_cagra" => Ok(Self::Cagra),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "unknown index kind {other:?}; expected 'exact', 'hnsw', 'tree', 'cagra', or 'auto'"
            )),
        }
    }

    pub const fn resolve(self, device: crate::Device) -> IndexDriver {
        match self {
            Self::Auto => IndexDriver::Auto,
            Self::Hnsw => IndexDriver::USearch,
            Self::Tree => IndexDriver::BpAnnDisk,
            Self::Cagra => IndexDriver::CuvsCagra,
            Self::Exact => match device {
                crate::Device::Metal => IndexDriver::Metal,
                crate::Device::Cuda => IndexDriver::Cuda,
                crate::Device::OpenCl => IndexDriver::OpenCl,
                crate::Device::WebGpu => IndexDriver::WebGpu,
                crate::Device::Cpu => IndexDriver::Exact,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[deser(rename_all = "snake_case")]
pub enum IndexDriver {
    #[default]
    Exact,
    /// Exact CPU/accelerator race calibrated from real query shapes.
    Auto,
    /// USearch HNSW shortlist with deterministic exact-distance reranking.
    #[deser(rename = "usearch")]
    USearch,
    /// B+ANN disk index (`EnnStorage::Disk` + `work_dir`).
    #[deser(rename = "bp_ann_disk")]
    BpAnnDisk,
    /// Apple Metal backend for native quantized-weight paths.
    Metal,
    /// OpenCL backend for native quantized-weight paths.
    #[deser(rename = "opencl")]
    OpenCl,
    /// Browser WebGPU (`wasm32`) exact `f32` backend.
    #[deser(rename = "webgpu")]
    WebGpu,
    /// NVIDIA CUDA exact index implemented with CUDA-Oxide.
    #[deser(rename = "cuda")]
    Cuda,
    /// NVIDIA cuVS exact brute-force index (`libcuvs_c`).
    #[deser(rename = "cuvs")]
    Cuvs,
    /// NVIDIA cuVS CAGRA graph index (`libcuvs_c`).
    #[deser(rename = "cuvs_cagra")]
    CuvsCagra,
}

impl IndexDriver {
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda | Self::Cuvs | Self::CuvsCagra)
    }

    pub const fn kind(self) -> IndexKind {
        match self {
            Self::Exact | Self::Metal | Self::OpenCl | Self::WebGpu | Self::Cuda | Self::Cuvs => {
                IndexKind::Exact
            }
            Self::Auto => IndexKind::Auto,
            Self::USearch => IndexKind::Hnsw,
            Self::BpAnnDisk => IndexKind::Tree,
            Self::CuvsCagra => IndexKind::Cagra,
        }
    }

    pub const fn device(self) -> crate::Device {
        match self {
            Self::Metal => crate::Device::Metal,
            Self::Cuda | Self::Cuvs | Self::CuvsCagra => crate::Device::Cuda,
            Self::OpenCl => crate::Device::OpenCl,
            Self::WebGpu => crate::Device::WebGpu,
            _ => crate::Device::Cpu,
        }
    }
}

pub fn disk_driver(driver: IndexDriver) -> bool {
    matches!(driver, IndexDriver::BpAnnDisk)
}

#[allow(dead_code)]
pub(crate) fn check_rows(rows: &ArrayView2<f64>, expected_dim: usize) -> Result<(), IndexError> {
    if rows.ncols() != expected_dim {
        return Err(IndexError::InvalidShape {
            expected: expected_dim,
            got: rows.ncols(),
        });
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn flatten_f32(a: &ArrayView2<f64>) -> Vec<f32> {
    a.iter().map(|v| *v as f32).collect()
}

pub(crate) fn pad_k(
    dist2s: Array2<f64>,
    idx: Array2<i64>,
    search_k: usize,
) -> (Array2<f64>, Array2<i64>) {
    use ndarray::{Axis, concatenate};
    let k_eff = dist2s.ncols();
    if k_eff >= search_k {
        return (dist2s, idx);
    }
    let n_query = dist2s.nrows();
    if k_eff == 0 {
        return (
            Array2::from_elem((n_query, search_k), f64::INFINITY),
            Array2::zeros((n_query, search_k)),
        );
    }
    let pad_w = search_k - k_eff;
    let pad_dist = Array2::from_elem((n_query, pad_w), f64::INFINITY);
    let far = idx.slice(ndarray::s![.., k_eff - 1..k_eff]).to_owned();
    let mut pad_idx = Array2::zeros((n_query, pad_w));
    for j in 0..pad_w {
        pad_idx.column_mut(j).assign(&far.column(0));
    }
    (
        concatenate![Axis(1), dist2s.view(), pad_dist.view()],
        concatenate![Axis(1), idx.view(), pad_idx.view()],
    )
}

#[allow(dead_code)]
pub(crate) fn unpack_search(
    n_query: usize,
    k: usize,
    distances: &[f32],
    labels: &[i64],
) -> (Array2<f64>, Array2<i64>) {
    let mut dist2s = Array2::zeros((n_query, k));
    let mut indices = Array2::zeros((n_query, k));
    for i in 0..n_query {
        for j in 0..k {
            let o = i * k + j;
            dist2s[[i, j]] = f64::from(distances[o]);
            indices[[i, j]] = labels[o];
        }
    }
    (dist2s, indices)
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry(f64, u64);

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

const BATCH_TILE: usize = 64;

#[inline(always)]
fn row_dist2(a: &[f64], b: &[f64], x_scale: Option<&[f64]>) -> f64 {
    match x_scale {
        Some(sc) => simd_scaled(a, b, sc),
        None => simd_l2(a, b),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ExactBackend {
    pub(crate) rows: ImLog,
    pub(crate) keys: Option<Arc<Vec<u64>>>,
    pub(crate) num_dim: usize,
    pub(crate) unscaled: bool,
}

impl ExactBackend {
    pub(crate) fn new(num_dim: usize, train_scaled: &ArrayView2<f64>) -> Result<Self, IndexError> {
        if train_scaled.ncols() != num_dim {
            return Err(IndexError::InvalidShape {
                expected: num_dim,
                got: train_scaled.ncols(),
            });
        }
        Ok(Self {
            rows: ImLog::from_array(train_scaled.to_owned()),
            keys: None,
            num_dim,
            unscaled: false,
        })
    }

    pub(crate) fn from_log(num_dim: usize, rows: ImLog) -> Self {
        Self {
            rows,
            keys: None,
            num_dim,
            unscaled: true,
        }
    }

    pub(crate) fn with_log(mut self, rows: ImLog) -> Self {
        self.rows = rows;
        self
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.nrows()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let row_bytes = self
            .rows
            .nrows()
            .saturating_mul(self.num_dim)
            .saturating_mul(std::mem::size_of::<f64>());
        let key_bytes = self
            .keys
            .as_ref()
            .map_or(0, |k| k.len().saturating_mul(std::mem::size_of::<u64>()));
        row_bytes.saturating_add(key_bytes)
    }

    pub fn rebuild(mut self, train_scaled: &ArrayView2<f64>) -> Result<Self, IndexError> {
        if train_scaled.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: train_scaled.ncols(),
            });
        }
        self.rows = ImLog::from_array(train_scaled.to_owned());
        self.keys = None;
        self.unscaled = false;
        Ok(self)
    }

    pub fn add(
        mut self,
        rows_scaled: &ArrayView2<f64>,
        start_key: u64,
    ) -> Result<Self, IndexError> {
        if rows_scaled.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: rows_scaled.ncols(),
            });
        }
        let n_extra = rows_scaled.nrows();
        if n_extra == 0 {
            return Ok(self);
        }
        let prev_len = self.rows.nrows();
        if self.keys.is_none() && start_key != prev_len as u64 {
            let mut explicit = Vec::with_capacity(prev_len + n_extra);
            explicit.extend(0..prev_len as u64);
            explicit.extend((0..n_extra).map(|i| start_key + i as u64));
            self.keys = Some(Arc::new(explicit));
        } else if let Some(ref mut explicit) = self.keys {
            Arc::make_mut(explicit).extend((0..n_extra).map(|i| start_key + i as u64));
        }
        self.rows = self
            .rows
            .push_rows(rows_scaled)
            .map_err(|e| IndexError::InvalidParameter(e.to_string()))?;
        Ok(self)
    }

    #[inline]
    fn search_row(
        &self,
        query: &[f64],
        x_scale: Option<&[f64]>,
        k_eff: usize,
        heap: &mut BinaryHeap<HeapEntry>,
        out_dist: &mut [f64],
        out_idx: &mut [i64],
    ) {
        if k_eff == 0 || self.rows.is_empty() {
            return;
        }
        heap.clear();
        let d = self.num_dim;
        let explicit = self.keys.as_deref().map(Vec::as_slice);
        if d == 0 {
            for r in 0..self.rows.nrows() {
                let key = explicit.map_or(r as u64, |ks| ks[r]);
                let cand = HeapEntry(0.0, key);
                if heap.len() < k_eff {
                    heap.push(cand);
                } else if let Some(&worst) = heap.peek()
                    && cand < worst
                {
                    *heap.peek_mut().expect("non-empty heap") = cand;
                }
            }
        } else {
            let slabs = self.rows.sealed_slabs();
            for (s_idx, slab) in slabs.iter().enumerate() {
                if heap.len() == k_eff
                    && let Some(&worst) = heap.peek()
                {
                    let geom = slab.geometry();
                    if geom.point_dist2(query, x_scale, worst.0) > worst.0 {
                        continue;
                    }
                }
                let start_r = s_idx * CHUNK_ROWS;
                let slice = slab.raw_slice();
                for (local_r, row) in slice.chunks_exact(d).enumerate() {
                    let dist2 = row_dist2(query, row, x_scale);
                    let global_r = start_r + local_r;
                    let key = explicit.map_or(global_r as u64, |ks| ks[global_r]);
                    let cand = HeapEntry(dist2, key);
                    if heap.len() < k_eff {
                        heap.push(cand);
                    } else if let Some(&worst) = heap.peek()
                        && cand < worst
                    {
                        *heap.peek_mut().expect("non-empty heap") = cand;
                    }
                }
            }
            let (tail_start, tail_slice, tail_nrows) = self.rows.tail_rows();
            if tail_nrows > 0 {
                for (local_r, row) in tail_slice.chunks_exact(d).enumerate() {
                    let dist2 = row_dist2(query, row, x_scale);
                    let global_r = tail_start + local_r;
                    let key = explicit.map_or(global_r as u64, |ks| ks[global_r]);
                    let cand = HeapEntry(dist2, key);
                    if heap.len() < k_eff {
                        heap.push(cand);
                    } else if let Some(&worst) = heap.peek()
                        && cand < worst
                    {
                        *heap.peek_mut().expect("non-empty heap") = cand;
                    }
                }
            }
        }
        let sorted = std::mem::take(heap).into_sorted_vec();
        for (ki, entry) in sorted.iter().enumerate() {
            out_dist[ki] = entry.0;
            out_idx[ki] = entry.1 as i64;
        }
        heap.reserve(k_eff.saturating_sub(heap.capacity()));
    }

    #[allow(clippy::too_many_arguments)]
    fn search_tile(
        &self,
        q_tile: &[f64],
        tile_len: usize,
        x_scale: Option<&[f64]>,
        inv_scale: Option<&[f32]>,
        inv_sq: Option<&[f32]>,
        slab_norms: &[[f32; CHUNK_ROWS]],
        k_eff: usize,
        shortlist_k: usize,
        a_buf: &mut [f32],
        q_sq: &mut [f32],
        dots: &mut [f32],
        shortlists: &mut [BinaryHeap<HeapEntry>],
        refine_heap: &mut BinaryHeap<HeapEntry>,
        out_dist: &mut [f64],
        out_idx: &mut [i64],
    ) {
        let d = self.num_dim;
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

        let (tail_start, tail_slice, tail_nrows) = self.rows.tail_rows();
        if tail_nrows > 0 {
            for b in 0..tile_len {
                let q_row = &q_tile[b * d..(b + 1) * d];
                let heap = &mut shortlists[b];
                for (local_r, row) in tail_slice.chunks_exact(d).enumerate() {
                    let dist2 = row_dist2(q_row, row, x_scale);
                    let cand = HeapEntry(dist2, (tail_start + local_r) as u64);
                    if heap.len() < shortlist_k {
                        heap.push(cand);
                    } else if let Some(&worst) = heap.peek()
                        && cand < worst
                    {
                        *heap.peek_mut().expect("non-empty heap") = cand;
                    }
                }
            }
        }

        let slabs = self.rows.sealed_slabs();
        let mut order: Vec<(usize, f64)> = slabs
            .iter()
            .enumerate()
            .map(|(s_idx, slab)| (s_idx, slab.geometry().box_dist2(&q_lo, &q_hi, x_scale)))
            .collect();
        order.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

        for &(s_idx, box_lb) in &order {
            if box_lb > 0.0 {
                let mut all_full = true;
                let mut max_worst = 0.0_f64;
                for heap in shortlists.iter().take(tile_len) {
                    if heap.len() < shortlist_k {
                        all_full = false;
                        break;
                    }
                    if let Some(&w) = heap.peek()
                        && w.0 > max_worst
                    {
                        max_worst = w.0;
                    }
                }
                if all_full && box_lb > max_worst * 1.0001 + 1e-9 {
                    break;
                }
            }

            let geom = slabs[s_idx].geometry();
            let mean = geom.mean();
            if let (Some(is), Some(is2)) = (inv_scale, inv_sq) {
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

            let a_view = ArrayView2::from_shape((tile_len, d), &a_buf[..tile_len * d])
                .expect("a_view shape");
            let mut dots_view = ndarray::ArrayViewMut2::from_shape(
                (tile_len, CHUNK_ROWS),
                &mut dots[..tile_len * CHUNK_ROWS],
            )
            .expect("dots_view shape");
            general_mat_mul(
                -2.0_f32,
                &a_view,
                &geom.cols_view(),
                0.0_f32,
                &mut dots_view,
            );

            let norms = &slab_norms[s_idx];
            let start_r = (s_idx * CHUNK_ROWS) as u64;
            for b in 0..tile_len {
                let heap = &mut shortlists[b];
                if box_lb > 0.0
                    && heap.len() == shortlist_k
                    && let Some(&w) = heap.peek()
                    && box_lb > w.0 * 1.0001 + 1e-9
                {
                    continue;
                }
                let q2 = q_sq[b];
                let d_row = &dots[b * CHUNK_ROWS..(b + 1) * CHUNK_ROWS];
                let mut worst = if heap.len() == shortlist_k {
                    heap.peek().map_or(f32::INFINITY, |e| e.0 as f32)
                } else {
                    f32::INFINITY
                };
                for r in 0..CHUNK_ROWS {
                    let est = (q2 + norms[r] + d_row[r]).max(0.0);
                    if est < worst || heap.len() < shortlist_k {
                        let cand = HeapEntry(f64::from(est), start_r + r as u64);
                        if heap.len() < shortlist_k {
                            heap.push(cand);
                            if heap.len() == shortlist_k {
                                worst = heap.peek().map_or(f32::INFINITY, |e| e.0 as f32);
                            }
                        } else if let Some(&w_ent) = heap.peek()
                            && cand < w_ent
                        {
                            *heap.peek_mut().expect("non-empty heap") = cand;
                            worst = heap.peek().map_or(f32::INFINITY, |e| e.0 as f32);
                        }
                    }
                }
            }
        }

        for b in 0..tile_len {
            let q_row = &q_tile[b * d..(b + 1) * d];
            refine_heap.clear();
            for entry in shortlists[b].iter() {
                let idx = entry.1 as usize;
                let exact = row_dist2(q_row, self.rows.row_slice(idx), x_scale);
                let cand = HeapEntry(exact, entry.1);
                if refine_heap.len() < k_eff {
                    refine_heap.push(cand);
                } else if let Some(&worst) = refine_heap.peek()
                    && cand < worst
                {
                    *refine_heap.peek_mut().expect("non-empty heap") = cand;
                }
            }
            let sorted = std::mem::take(refine_heap).into_sorted_vec();
            let d_out = &mut out_dist[b * k_eff..(b + 1) * k_eff];
            let i_out = &mut out_idx[b * k_eff..(b + 1) * k_eff];
            for (ki, ent) in sorted.iter().enumerate() {
                d_out[ki] = ent.0;
                i_out[ki] = ent.1 as i64;
            }
            refine_heap.reserve(k_eff.saturating_sub(refine_heap.capacity()));
        }
    }

    pub fn search(
        &self,
        queries_scaled: &ArrayView2<f64>,
        k_eff: usize,
        search_k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        self.search_scaled(queries_scaled, None, k_eff, search_k)
    }

    pub(crate) fn search_scaled(
        &self,
        queries: &ArrayView2<f64>,
        x_scale: Option<&[f64]>,
        k_eff: usize,
        search_k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        if queries.ncols() != self.num_dim {
            return Err(IndexError::InvalidShape {
                expected: self.num_dim,
                got: queries.ncols(),
            });
        }
        let n_query = queries.nrows();
        let n_train = self.len();
        if n_query == 0 || k_eff == 0 || n_train == 0 {
            let dist2s = Array2::zeros((n_query, k_eff));
            let indices = Array2::zeros((n_query, k_eff));
            return Ok(pad_k(dist2s, indices, search_k));
        }

        let q_std = queries.as_standard_layout();
        let q_slice = q_std.as_slice().expect("standard layout queries");
        let d = self.num_dim;
        let mut flat_dist = vec![0.0_f64; n_query * k_eff];
        let mut flat_idx = vec![0_i64; n_query * k_eff];

        let slabs = self.rows.sealed_slabs();
        if n_query >= 8 && !slabs.is_empty() && d > 0 && self.keys.is_none() {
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
            let shortlist_k = (k_eff + 16).min(n_train);

            #[cfg(not(target_arch = "wasm32"))]
            {
                flat_dist
                    .par_chunks_mut(BATCH_TILE * k_eff)
                    .zip(flat_idx.par_chunks_mut(BATCH_TILE * k_eff))
                    .enumerate()
                    .for_each_init(
                        || {
                            (
                                vec![0.0_f32; BATCH_TILE * d],
                                vec![0.0_f32; BATCH_TILE],
                                vec![0.0_f32; BATCH_TILE * CHUNK_ROWS],
                                (0..BATCH_TILE)
                                    .map(|_| BinaryHeap::with_capacity(shortlist_k))
                                    .collect::<Vec<_>>(),
                                BinaryHeap::with_capacity(k_eff),
                            )
                        },
                        |(a_buf, q_sq, dots, shortlists, refine_heap), (tile_i, (d_out, i_out))| {
                            let start_q = tile_i * BATCH_TILE;
                            let tile_len = d_out.len() / k_eff;
                            let q_tile = &q_slice[start_q * d..(start_q + tile_len) * d];
                            self.search_tile(
                                q_tile,
                                tile_len,
                                x_scale,
                                inv_scale.as_deref(),
                                inv_sq.as_deref(),
                                &slab_norms,
                                k_eff,
                                shortlist_k,
                                a_buf,
                                q_sq,
                                dots,
                                shortlists,
                                refine_heap,
                                d_out,
                                i_out,
                            );
                        },
                    );
            }
            #[cfg(target_arch = "wasm32")]
            {
                let mut a_buf = vec![0.0_f32; BATCH_TILE * d];
                let mut q_sq = vec![0.0_f32; BATCH_TILE];
                let mut dots = vec![0.0_f32; BATCH_TILE * CHUNK_ROWS];
                let mut shortlists: Vec<_> = (0..BATCH_TILE)
                    .map(|_| BinaryHeap::with_capacity(shortlist_k))
                    .collect();
                let mut refine_heap = BinaryHeap::with_capacity(k_eff);
                let mut start_q = 0;
                while start_q < n_query {
                    let tile_len = (n_query - start_q).min(BATCH_TILE);
                    let q_tile = &q_slice[start_q * d..(start_q + tile_len) * d];
                    let d_out = &mut flat_dist[start_q * k_eff..(start_q + tile_len) * k_eff];
                    let i_out = &mut flat_idx[start_q * k_eff..(start_q + tile_len) * k_eff];
                    self.search_tile(
                        q_tile,
                        tile_len,
                        x_scale,
                        inv_scale.as_deref(),
                        inv_sq.as_deref(),
                        &slab_norms,
                        k_eff,
                        shortlist_k,
                        &mut a_buf,
                        &mut q_sq,
                        &mut dots,
                        &mut shortlists,
                        &mut refine_heap,
                        d_out,
                        i_out,
                    );
                    start_q += tile_len;
                }
            }

            let dist2s = Array2::from_shape_vec((n_query, k_eff), flat_dist)
                .expect("flat_dist shape matches (n_query, k_eff)");
            let indices = Array2::from_shape_vec((n_query, k_eff), flat_idx)
                .expect("flat_idx shape matches (n_query, k_eff)");
            return Ok(pad_k(dist2s, indices, search_k));
        }

        #[cfg(not(target_arch = "wasm32"))]
        let parallel =
            n_query >= 4 && n_query.saturating_mul(n_train).saturating_mul(d.max(1)) >= 16_384;
        #[cfg(target_arch = "wasm32")]
        let parallel = false;

        if parallel {
            #[cfg(not(target_arch = "wasm32"))]
            {
                flat_dist
                    .par_chunks_mut(k_eff)
                    .zip(flat_idx.par_chunks_mut(k_eff))
                    .enumerate()
                    .for_each_init(
                        || BinaryHeap::with_capacity(k_eff),
                        |heap, (qi, (d_out, i_out))| {
                            let q_row = if d == 0 {
                                &[][..]
                            } else {
                                &q_slice[qi * d..(qi + 1) * d]
                            };
                            self.search_row(q_row, x_scale, k_eff, heap, d_out, i_out);
                        },
                    );
            }
        } else {
            let mut heap = BinaryHeap::with_capacity(k_eff);
            for qi in 0..n_query {
                let q_row = if d == 0 {
                    &[][..]
                } else {
                    &q_slice[qi * d..(qi + 1) * d]
                };
                let d_out = &mut flat_dist[qi * k_eff..(qi + 1) * k_eff];
                let i_out = &mut flat_idx[qi * k_eff..(qi + 1) * k_eff];
                self.search_row(q_row, x_scale, k_eff, &mut heap, d_out, i_out);
            }
        }

        let dist2s = Array2::from_shape_vec((n_query, k_eff), flat_dist)
            .expect("flat_dist shape matches (n_query, k_eff)");
        let indices = Array2::from_shape_vec((n_query, k_eff), flat_idx)
            .expect("flat_idx shape matches (n_query, k_eff)");
        Ok(pad_k(dist2s, indices, search_k))
    }

    pub fn search_profile(
        &self,
        queries_scaled: &ArrayView2<f64>,
        k_eff: usize,
        search_k: usize,
    ) -> Result<((Array2<f64>, Array2<i64>), Option<crate::knn::KnnProfile>), IndexError> {
        let output = self.search(queries_scaled, k_eff, search_k)?;
        Ok((output, None))
    }
}

#[cfg(test)]
mod exact_tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn cow_append() {
        let base = Array2::from_shape_fn((300, 4), |(i, j)| (i * 4 + j) as f64 * 0.01);
        let b0 = ExactBackend::new(4, &base.view()).unwrap();
        let b1_clone = b0.clone();
        let extra = Array2::from_shape_fn((20, 4), |(i, j)| (1000 + i * 4 + j) as f64 * 0.01);
        let b1 = b1_clone.add(&extra.view(), 300).unwrap();
        assert_eq!(b0.len(), 300);
        assert_eq!(b1.len(), 320);
        assert!(b0.rows.shares_slabs(&b1.rows));
        assert!(b1.keys.is_none());
    }

    #[test]
    fn custom_keys() {
        let base = Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 1.0, 1.0]).unwrap();
        let b0 = ExactBackend::new(2, &base.view()).unwrap();
        let extra = Array2::from_shape_vec((1, 2), vec![0.1, 0.1]).unwrap();
        let b1 = b0.add(&extra.view(), 42).unwrap();
        let q = Array2::from_shape_vec((1, 2), vec![0.05, 0.05]).unwrap();
        let (_, idx) = b1.search(&q.view(), 2, 2).unwrap();
        assert_eq!(idx[[0, 0]], 0);
        assert_eq!(idx[[0, 1]], 42);
    }
}
