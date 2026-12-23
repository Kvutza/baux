//! Browser WebGPU (`wasm32`) C-ABI bridge and exact `f32` compute kernels.
//!
//! When compiled for `wasm32`, this module links against host-provided
//! JS/WebGPU bridge symbols (`bauxgpu_*`, see
//! `forest/theme/webgpu_bridge.js`). On CPU and host builds, exact `f32`
//! reference implementations back `dense_apply`, `dense_dist2`, `DenseLinear`,
//! and unit tests.

use ndarray::{Array2, ArrayView2};

use crate::Device;
use crate::error::IndexError;

fn check_rows(rows: &ArrayView2<f64>, expected_dim: usize) -> Result<(), IndexError> {
    if rows.ncols() != expected_dim {
        return Err(IndexError::InvalidShape {
            expected: expected_dim,
            got: rows.ncols(),
        });
    }
    Ok(())
}

fn flatten_f32(a: &ArrayView2<f64>) -> Vec<f32> {
    a.iter().map(|v| *v as f32).collect()
}

fn pad_k(dist2s: Array2<f64>, idx: Array2<i64>, search_k: usize) -> (Array2<f64>, Array2<i64>) {
    use ndarray::{Axis, concatenate};
    let k_eff = dist2s.ncols();
    if k_eff >= search_k {
        return (dist2s, idx);
    }
    let n_query = dist2s.nrows();
    if k_eff == 0 {
        return (
            Array2::from_elem((n_query, search_k), f64::INFINITY),
            Array2::from_elem((n_query, search_k), -1i64),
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

fn unpack_search(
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

mod dense;
mod layer;
mod posterior;

pub use dense::{
    WEBGPU_SENTINEL, WeightSelectOutput, WeightSelectParams, cpu_denseapply, cpu_exactdist,
    cpu_knntopk, cpu_weightselect,
};
use dense::{check_denseapply, check_exactdist, check_knntopk, check_weightselect};
use posterior::check_posterior;
pub use posterior::{PosteriorKernelSpec, WebGpuPosterior, cpu_posterior};

/// DLPack device type code for WebGPU (`kDLWebGPU = 15`).
pub const WEBGPU_DEVICE: i32 = 15;

/// Default variance floor matching `ir::bo` ENN moments and `webgpu_bridge.js`.
pub const DEFAULT_EPSILON: f32 = 1e-9;

#[cfg(target_arch = "wasm32")]
unsafe extern "C" {
    /// Returns nonzero (`1`) if WebGPU bridge is active and initialized, `0`
    /// otherwise.
    pub fn bauxgpu_available() -> i32;

    /// Allocates a WebGPU storage buffer of at least `bytes` bytes; returns
    /// non-zero handle or `0` on failure.
    pub fn bauxgpu_alloc(bytes: usize) -> u32;

    /// Frees a WebGPU buffer handle; returns `0` on success, nonzero on error.
    pub fn bauxgpu_free(handle: u32) -> i32;

    /// Copies `len` `f32` values from buffer `handle` into `out_ptr`; returns
    /// `0` on success.
    pub fn bauxgpu_readf32(handle: u32, out_ptr: *mut f32, len: usize) -> i32;

    /// Computes `[q, n]` squared Euclidean distances (optionally scaled by
    /// `inv_scale2[d]`); returns `0` on success.
    pub fn bauxgpu_exactdist(
        q: usize,
        n: usize,
        d: usize,
        queries: *const f32,
        rows: *const f32,
        inv_scale2: *const f32,
        out_dist2: *mut f32,
    ) -> i32;

    /// Reduces `[q, n]` squared distances to ascending top-`k` distances and
    /// indices after skipping `skip`; returns `0` on success.
    pub fn bauxgpu_knntopk(
        q: usize,
        n: usize,
        k: usize,
        skip: usize,
        dist2: *const f32,
        out_dist: *mut f32,
        out_idx: *mut u32,
    ) -> i32;

    /// Evaluates weighted ENN posterior summary `[queries * metrics * 4]`,
    /// selected IDs `[queries, k]`, and weights `[queries, k, metrics]`;
    /// returns `0` on success.
    pub fn bauxgpu_posterior(
        queries: usize,
        n: usize,
        metrics: usize,
        input_k: usize,
        k: usize,
        skip: usize,
        epistemic_scale: f32,
        aleatoric_scale: f32,
        epsilon: f32,
        observation_noise: i32,
        distances: *const f32,
        ids: *const u32,
        outcomes: *const f32,
        variances: *const f32,
        scales: *const f32,
        out_summary: *mut f32,
        out_selected: *mut u32,
        out_weights: *mut f32,
    ) -> i32;

    /// Evaluates tiled `f32` linear projection `Y[m, n] = X[m, k] @ W[n, k]^T +
    /// bias[n]`; returns `0` on success.
    pub fn bauxgpu_denseapply(
        m: usize,
        n: usize,
        k: usize,
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        y: *mut f32,
    ) -> i32;

    /// Evaluates pairwise `f32` squared Euclidean distance `||A[q, d] - B[n,
    /// d]||^2`; returns `0` on success.
    pub fn bauxgpu_densedist2(
        q: usize,
        n: usize,
        d: usize,
        a: *const f32,
        b: *const f32,
        out_dist2: *mut f32,
    ) -> i32;

    /// Scores candidates (`mode`: 0=UCB, 1=Thompson, 2=mean), selects per-batch
    /// argmax, and computes optional softmax probabilities; returns `0` on
    /// success.
    pub fn bauxgpu_weightselect(
        batch: usize,
        candidates: usize,
        mode: u32,
        emit_softmax: i32,
        beta: f32,
        temperature: f32,
        min_prob: f32,
        mu: *const f32,
        se: *const f32,
        z: *const f32,
        out_scores: *mut f32,
        out_probs: *mut f32,
        out_best_idx: *mut u32,
        out_best_score: *mut f32,
    ) -> i32;
}

/// Returns `true` when the runtime WebGPU bridge is active.
#[inline]
pub fn is_available() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: side-effect-free capability check imported from host bridge.
        unsafe { bauxgpu_available() != 0 }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        false
    }
}

/// RAII handle to a host WebGPU storage buffer.
#[derive(Debug)]
pub struct WebGpuBuffer {
    handle: u32,
    bytes: usize,
}

impl WebGpuBuffer {
    /// Returns the opaque non-zero JS/WebGPU buffer handle.
    pub const fn handle(&self) -> u32 {
        self.handle
    }

    /// Returns the requested allocation size in bytes.
    pub const fn len_bytes(&self) -> usize {
        self.bytes
    }

    /// Reads `len` `f32` elements from this buffer into host/WASM memory.
    pub fn read_f32(&self, len: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; len];
        read_buffer(self.handle, &mut out)?;
        Ok(out)
    }
}

impl Drop for WebGpuBuffer {
    fn drop(&mut self) {
        if self.handle != 0 {
            let _ = buffer_free(self.handle);
            self.handle = 0;
        }
    }
}

/// Allocates a WebGPU storage buffer of `bytes` bytes (must be positive).
pub fn buffer_alloc(bytes: usize) -> Result<WebGpuBuffer, String> {
    if bytes == 0 {
        return Err("WebGPU buffer allocation requires bytes > 0".into());
    }
    #[cfg(target_arch = "wasm32")]
    {
        ensure_bridge()?;
        // SAFETY: validated positive byte count; host returns non-zero handle
        // or 0.
        let handle = unsafe { bauxgpu_alloc(bytes) };
        if handle == 0 {
            return Err(format!("WebGPU buffer_alloc failed for {bytes} bytes"));
        }
        Ok(WebGpuBuffer { handle, bytes })
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = bytes;
        Err("webgpu backend was not compiled into this library".into())
    }
}

/// Frees a raw WebGPU buffer handle allocated by `bauxgpu_alloc`.
pub fn buffer_free(handle: u32) -> Result<(), String> {
    if handle == 0 {
        return Err("cannot free null WebGPU buffer handle (0)".into());
    }
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: zero return indicates handle freed.
        let rc = unsafe { bauxgpu_free(handle) };
        if rc != 0 {
            return Err(format!("bauxgpu_free({handle}) returned error {rc}"));
        }
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = handle;
        Err("webgpu backend was not compiled into this library".into())
    }
}

/// Reads `out.len()` `f32` values from raw WebGPU buffer handle into `out`.
pub fn read_buffer(handle: u32, out: &mut [f32]) -> Result<(), String> {
    if handle == 0 {
        return Err("invalid null WebGPU buffer handle (0)".into());
    }
    if out.is_empty() {
        return Err("WebGPU buffer read requires len > 0".into());
    }
    #[cfg(target_arch = "wasm32")]
    {
        ensure_bridge()?;
        // SAFETY: `out` is a valid non-empty mutable slice of `out.len()` f32
        // values.
        let rc = unsafe { bauxgpu_readf32(handle, out.as_mut_ptr(), out.len()) };
        if rc != 0 {
            return Err(format!(
                "bauxgpu_readf32({handle}, len={}) returned error {rc}",
                out.len()
            ));
        }
        Ok(())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = out;
        Err("webgpu backend was not compiled into this library".into())
    }
}

#[cfg(target_arch = "wasm32")]
fn ensure_bridge() -> Result<(), String> {
    if is_available() {
        Ok(())
    } else {
        Err("WebGPU runtime bridge is unavailable or uninitialized".into())
    }
}

pub(super) fn resolve_device(device: Device) -> Result<bool, String> {
    match device {
        Device::Cpu => Ok(false),
        Device::WebGpu => {
            #[cfg(target_arch = "wasm32")]
            {
                ensure_bridge()?;
                Ok(true)
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                Err("webgpu backend was not compiled into this library".into())
            }
        }
        other => Err(format!(
            "unsupported device '{}' for dense f32 kernel; expected 'cpu' or 'webgpu'",
            other.name()
        )),
    }
}

/// Dispatches exact `f32` squared distances to WebGPU (`wasm32`) or CPU.
pub fn exact_dist(
    q: usize,
    n: usize,
    d: usize,
    queries: &[f32],
    rows: &[f32],
    inv_scale2: Option<&[f32]>,
    device: Device,
) -> Result<Vec<f32>, String> {
    if !resolve_device(device)? {
        return cpu_exactdist(q, n, d, queries, rows, inv_scale2);
    }
    let qn = check_exactdist(q, n, d, queries, rows, inv_scale2, "queries", "rows")?;
    #[cfg(target_arch = "wasm32")]
    {
        let mut out = vec![0.0f32; qn];
        let scale_ptr = inv_scale2.map_or(std::ptr::null(), |s| s.as_ptr());
        // SAFETY: validated non-empty slices of exact required lengths.
        let rc = unsafe {
            bauxgpu_exactdist(
                q,
                n,
                d,
                queries.as_ptr(),
                rows.as_ptr(),
                scale_ptr,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("bauxgpu_exactdist returned error {rc}"));
        }
        Ok(out)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = qn;
        unreachable!("resolve_device forbids WebGpu outside wasm32")
    }
}

/// Dispatches `f32` top-`k` selection to WebGPU (`wasm32`) or CPU.
pub fn knn_topk(
    q: usize,
    n: usize,
    k: usize,
    skip: usize,
    dist2: &[f32],
    device: Device,
) -> Result<(Vec<f32>, Vec<u32>), String> {
    if !resolve_device(device)? {
        return cpu_knntopk(q, n, k, skip, dist2);
    }
    let qk = check_knntopk(q, n, k, skip, dist2)?;

    #[cfg(target_arch = "wasm32")]
    {
        let mut out_dist = vec![0.0f32; qk];
        let mut out_idx = vec![WEBGPU_SENTINEL; qk];
        // SAFETY: validated input and preallocated output buffers.
        let rc = unsafe {
            bauxgpu_knntopk(
                q,
                n,
                k,
                skip,
                dist2.as_ptr(),
                out_dist.as_mut_ptr(),
                out_idx.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("bauxgpu_knntopk returned error {rc}"));
        }
        Ok((out_dist, out_idx))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = qk;
        unreachable!("resolve_device forbids WebGpu outside wasm32")
    }
}

/// Evaluates `Y[m, n] = X[m, k] @ W[n, k]^T + bias[n]` on CPU or WebGPU.
pub fn dense_apply(
    m: usize,
    n: usize,
    k: usize,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    device: Device,
) -> Result<Vec<f32>, String> {
    if !resolve_device(device)? {
        return cpu_denseapply(m, n, k, x, w, bias);
    }
    let mn = check_denseapply(m, n, k, x, w, bias)?;

    #[cfg(target_arch = "wasm32")]
    {
        let mut y = vec![0.0f32; mn];
        let b_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
        // SAFETY: validated non-empty matrices and optional bias vector.
        let rc =
            unsafe { bauxgpu_denseapply(m, n, k, x.as_ptr(), w.as_ptr(), b_ptr, y.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("bauxgpu_denseapply returned error {rc}"));
        }
        Ok(y)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = mn;
        unreachable!("resolve_device forbids WebGpu outside wasm32")
    }
}

/// Evaluates pairwise `f32` squared distances `||A[q, d] - B[n, d]||^2` on CPU
/// or WebGPU.
pub fn dense_dist2(
    q: usize,
    n: usize,
    d: usize,
    a: &[f32],
    b: &[f32],
    device: Device,
) -> Result<Vec<f32>, String> {
    if !resolve_device(device)? {
        return cpu_exactdist(q, n, d, a, b, None);
    }
    let qn = check_exactdist(q, n, d, a, b, None, "a", "b")?;

    #[cfg(target_arch = "wasm32")]
    {
        let mut out = vec![0.0f32; qn];
        // SAFETY: validated non-empty matrices of exact lengths.
        let rc = unsafe { bauxgpu_densedist2(q, n, d, a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("bauxgpu_densedist2 returned error {rc}"));
        }
        Ok(out)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = qn;
        unreachable!("resolve_device forbids WebGpu outside wasm32")
    }
}

/// Evaluates candidate selection on CPU or WebGPU (`wasm32`).
pub fn weight_select(
    batch: usize,
    candidates: usize,
    params: WeightSelectParams,
    mu: &[f32],
    se: &[f32],
    z: Option<&[f32]>,
    device: Device,
) -> Result<WeightSelectOutput, String> {
    if !resolve_device(device)? {
        return cpu_weightselect(batch, candidates, params, mu, se, z);
    }
    let bc = check_weightselect(batch, candidates, params, mu, se, z)?;

    #[cfg(target_arch = "wasm32")]
    {
        let mut scores = vec![0.0f32; bc];
        let mut probs = vec![0.0f32; bc];
        let mut best_idx = vec![WEBGPU_SENTINEL; batch];
        let mut best_score = vec![0.0f32; batch];
        let z_ptr = z.map_or(std::ptr::null(), |v| v.as_ptr());
        // SAFETY: validated batch, candidates, input slices, and output
        // allocations.
        let rc = unsafe {
            bauxgpu_weightselect(
                batch,
                candidates,
                params.mode,
                i32::from(params.emit_softmax),
                params.beta,
                params.temperature,
                params.min_prob,
                mu.as_ptr(),
                se.as_ptr(),
                z_ptr,
                scores.as_mut_ptr(),
                probs.as_mut_ptr(),
                best_idx.as_mut_ptr(),
                best_score.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("bauxgpu_weightselect returned error {rc}"));
        }
        Ok(WeightSelectOutput {
            scores,
            probs,
            best_idx,
            best_score,
        })
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = bc;
        unreachable!("resolve_device forbids WebGpu outside wasm32")
    }
}

/// Immutable `f32` linear projection layer executing on CPU or WebGPU
/// (`wasm32`).
#[derive(Debug, Clone)]
pub struct DenseLinear {
    pub(super) out_features: usize,
    pub(super) in_features: usize,
    pub(super) weight: Vec<f32>,
    pub(super) bias: Option<Vec<f32>>,
    pub(super) device: Device,
}

/// Dispatches weighted ENN posterior evaluation to WebGPU (`wasm32`) or CPU.
pub fn eval_posterior(
    spec: PosteriorKernelSpec,
    distances: &[f32],
    ids: &[u32],
    outcomes: &[f32],
    variances: Option<&[f32]>,
    scales: &[f32],
    device: Device,
) -> Result<WebGpuPosterior, String> {
    if !resolve_device(device)? {
        return cpu_posterior(spec, distances, ids, outcomes, variances, scales);
    }
    let (summary_len, qk, qkm) =
        check_posterior(&spec, distances, ids, outcomes, variances, scales)?;

    #[cfg(target_arch = "wasm32")]
    {
        let mut summary = vec![0.0f32; summary_len];
        let mut selected = vec![WEBGPU_SENTINEL; qk];
        let mut weights = vec![0.0f32; qkm];
        let var_ptr = variances.map_or(std::ptr::null(), |v| v.as_ptr());
        // SAFETY: validated shapes and bounds for all input/output buffers.
        let rc = unsafe {
            bauxgpu_posterior(
                spec.queries,
                spec.n,
                spec.metrics,
                spec.input_k,
                spec.k,
                spec.skip,
                spec.epistemic_scale,
                spec.aleatoric_scale,
                spec.epsilon,
                i32::from(spec.observation_noise),
                distances.as_ptr(),
                ids.as_ptr(),
                outcomes.as_ptr(),
                var_ptr,
                scales.as_ptr(),
                summary.as_mut_ptr(),
                selected.as_mut_ptr(),
                weights.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("bauxgpu_posterior returned error {rc}"));
        }
        WebGpuPosterior::from_packed(
            spec.queries,
            spec.metrics,
            spec.k,
            &summary,
            selected,
            weights,
        )
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (summary_len, qk, qkm);
        unreachable!("resolve_device forbids WebGpu outside wasm32")
    }
}

/// Exact `f32` neighbor index backed by WebGPU (`wasm32`) or CPU `f32` fallback
/// for testing.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
#[derive(Clone)]
pub(crate) struct WebGpuIndex {
    rows_f32: Vec<f32>,
    keys: Vec<u64>,
    n_rows: usize,
    num_dim: usize,
    device: Device,
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
impl WebGpuIndex {
    /// Builds a WebGPU exact `f32` index when the `wasm32` WebGPU bridge is
    /// active.
    pub(crate) fn new(num_dim: usize, train_scaled: &ArrayView2<f64>) -> Result<Self, IndexError> {
        if !is_available() {
            return Err(IndexError::InvalidParameter(
                "WebGPU index is unavailable; target wasm32 with active webgpu bridge".to_string(),
            ));
        }
        Self::with_device(num_dim, train_scaled, Device::WebGpu)
    }

    fn with_device(
        num_dim: usize,
        train_scaled: &ArrayView2<f64>,
        device: Device,
    ) -> Result<Self, IndexError> {
        check_rows(train_scaled, num_dim)?;
        Ok(Self {
            rows_f32: flatten_f32(train_scaled),
            keys: (0..train_scaled.nrows()).map(|i| i as u64).collect(),
            n_rows: train_scaled.nrows(),
            num_dim,
            device,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.n_rows
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.rows_f32
            .len()
            .saturating_mul(std::mem::size_of::<f32>())
            + self.keys.len().saturating_mul(std::mem::size_of::<u64>())
    }

    pub(crate) fn rebuild(&mut self, train_scaled: &ArrayView2<f64>) -> Result<(), IndexError> {
        check_rows(train_scaled, self.num_dim)?;
        self.rows_f32 = flatten_f32(train_scaled);
        self.n_rows = train_scaled.nrows();
        self.keys = (0..self.n_rows).map(|i| i as u64).collect();
        Ok(())
    }

    pub(crate) fn add(
        &mut self,
        rows_scaled: &ArrayView2<f64>,
        start_key: u64,
    ) -> Result<(), IndexError> {
        check_rows(rows_scaled, self.num_dim)?;
        if rows_scaled.nrows() == 0 {
            return Ok(());
        }
        self.rows_f32.extend(flatten_f32(rows_scaled));
        let added = rows_scaled.nrows();
        self.keys.extend((0..added).map(|i| start_key + i as u64));
        self.n_rows += added;
        Ok(())
    }

    pub(crate) fn search(
        &self,
        queries_scaled: &ArrayView2<f64>,
        k_eff: usize,
        search_k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), IndexError> {
        check_rows(queries_scaled, self.num_dim)?;
        let n_query = queries_scaled.nrows();
        if n_query == 0 || k_eff == 0 || self.n_rows == 0 {
            return Ok(pad_k(
                Array2::zeros((n_query, 0)),
                Array2::zeros((n_query, 0)),
                search_k,
            ));
        }
        let k = k_eff.min(self.n_rows);
        let q_f32 = flatten_f32(queries_scaled);
        let dist2 = exact_dist(
            n_query,
            self.n_rows,
            self.num_dim,
            &q_f32,
            &self.rows_f32,
            None,
            self.device,
        )
        .map_err(IndexError::InvalidParameter)?;
        let (dists, raw_idx) = knn_topk(n_query, self.n_rows, k, 0, &dist2, self.device)
            .map_err(IndexError::InvalidParameter)?;
        let labels: Vec<i64> = raw_idx
            .into_iter()
            .map(|slot| self.keys.get(slot as usize).map_or(-1, |&key| key as i64))
            .collect();
        let (dist2s, idx) = unpack_search(n_query, k, &dists, &labels);
        Ok(pad_k(dist2s, idx, search_k))
    }

    /// Computes raw `(distances, ids)` top-`(skip + k)` search needed by
    /// `device_posterior`.
    pub(crate) fn raw_topk(
        &self,
        queries_f32: &[f32],
        n_query: usize,
        input_k: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), String> {
        let dist2 = exact_dist(
            n_query,
            self.n_rows,
            self.num_dim,
            queries_f32,
            &self.rows_f32,
            None,
            self.device,
        )?;
        knn_topk(n_query, self.n_rows, input_k, 0, &dist2, self.device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn host_rejects() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert!(!is_available());
            assert!(buffer_alloc(16).is_err());
            assert!(buffer_free(1).is_err());
            let mut out = [0.0f32; 4];
            assert!(read_buffer(1, &mut out).is_err());
            assert!(dense_apply(1, 1, 1, &[1.0], &[1.0], None, Device::WebGpu).is_err());
        }
        assert!(buffer_alloc(0).is_err());
        assert!(buffer_free(0).is_err());
    }

    #[test]
    fn exactdist_ties() {
        let queries = vec![0.0f32, 0.0, 2.0, 0.0];
        let rows = vec![1.0f32, 0.0, -1.0, 0.0, 3.0, 0.0];
        let dist2 = exact_dist(2, 3, 2, &queries, &rows, None, Device::Cpu).unwrap();
        assert_eq!(dist2, vec![1.0, 1.0, 9.0, 1.0, 9.0, 1.0]);

        let (d_top, idx_top) = knn_topk(2, 3, 2, 1, &dist2, Device::Cpu).unwrap();
        assert_eq!(d_top, vec![1.0, 9.0, 1.0, 9.0]);
        assert_eq!(idx_top, vec![1, 2, 2, 1]);
    }

    #[test]
    fn test_densedist2() {
        let weight = vec![1.0f32, 2.0, 3.0, -1.0, 0.0, 1.0];
        let bias = Some(vec![0.5f32, -0.5]);
        let layer = DenseLinear::new(2, 3, weight.clone(), bias.clone(), Device::Cpu).unwrap();
        let x = vec![2.0f32, 1.0, -1.0, 0.0, 3.0, 2.0];
        let y = layer.apply(2, &x).unwrap();
        let expected = vec![
            2.0 * 1.0 + 1.0 * 2.0 + (-1.0) * 3.0 + 0.5,
            2.0 * (-1.0) + (-1.0) * 1.0 - 0.5,
            1.0 * 0.0 + 2.0 * 3.0 + 3.0 * 2.0 + 0.5,
            2.0 - 0.5,
        ];
        assert_eq!(y, expected);
        assert_eq!(
            dense_apply(2, 2, 3, &x, &weight, bias.as_deref(), Device::Cpu).unwrap(),
            expected
        );

        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![1.0f32, 0.0, 2.0, 4.0];
        let d2 = dense_dist2(2, 2, 2, &a, &b, Device::Cpu).unwrap();
        assert_eq!(d2, vec![4.0, 5.0, 20.0, 1.0]);
    }

    #[test]
    fn posterior_select() {
        let distances = vec![0.25f32, 1.0, 4.0];
        let ids = vec![0u32, 1, 2];
        let outcomes = vec![2.0f32, 4.0, 8.0];
        let scales = vec![1.5f32];
        let spec = PosteriorKernelSpec {
            queries: 1,
            n: 3,
            metrics: 1,
            input_k: 3,
            k: 2,
            skip: 0,
            epistemic_scale: 1.0,
            aleatoric_scale: 0.0,
            epsilon: DEFAULT_EPSILON,
            observation_noise: true,
        };
        let post = eval_posterior(
            spec,
            &distances,
            &ids,
            &outcomes,
            None,
            &scales,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(post.queries, 1);
        assert_eq!(post.metrics, 1);
        assert_eq!(post.indices, vec![0, 1]);
        assert!((post.means[0] - 2.4).abs() < 1e-5);
        let draws = post.draw(&[11, 22]).unwrap();
        assert_eq!(draws.len(), 2);

        let sel = weight_select(
            1,
            3,
            WeightSelectParams {
                mode: 0,
                emit_softmax: true,
                beta: 2.0,
                temperature: 1.0,
                min_prob: 0.01,
            },
            &[1.0, 2.0, 2.0],
            &[0.1, 0.5, 0.5],
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(sel.best_idx, vec![1]);
        assert!((sel.best_score[0] - 3.0).abs() < 1e-6);
        assert!(sel.probs.iter().all(|&p| p >= 0.01));
    }

    #[test]
    fn index_parity() {
        let train = array![[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]];
        let mut idx = WebGpuIndex::with_device(2, &train.view(), Device::Cpu).unwrap();
        idx.add(&array![[3.0, 0.0]].view(), 10).unwrap();
        assert_eq!(idx.len(), 4);
        let (d, ids) = idx.search(&array![[3.1, 0.0]].view(), 2, 2).unwrap();
        assert_eq!(ids[[0, 0]], 10);
        assert_eq!(ids[[0, 1]], 1);
        assert!((d[[0, 0]] - 0.01).abs() < 1e-5);
    }
}
