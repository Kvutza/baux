//! Immutable ENN posterior snapshots whose arrays remain on the selected
//! device.
#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
    target_arch = "wasm32"
))]
use crate::knn::KnnBackend;
use crate::{ENN, ENNParams, PosteriorFlags};

enum Storage {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal(crate::knn::metal_index::MetalPosterior),
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    Cuda(baux_cuda::DevicePosterior),
    #[cfg(target_arch = "wasm32")]
    WebGpu(crate::webgpu::WebGpuPosterior),
}

pub struct Posterior {
    storage: Storage,
    pub rows: usize,
    pub metrics: usize,
}

pub enum PosteriorDraw {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal(metal::Buffer),
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
    Cuda(baux_cuda::DeviceDraw),
    #[cfg(target_arch = "wasm32")]
    WebGpu(Vec<f32>),
    #[cfg(not(any(
        all(target_os = "macos", feature = "metal"),
        all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
        target_arch = "wasm32"
    )))]
    Unavailable,
}

pub type DevicePosterior = Posterior;
pub type DeviceDraw = PosteriorDraw;

impl ENN {
    /// Ensure in-memory index is synced and evaluate contiguous FP32 device
    /// queries.
    ///
    /// # Safety
    /// pointer is a retained CUDA allocation (device 2), MTLBuffer (device 8),
    /// or WebGPU handle / linear-memory pointer (device 15) covering
    /// rows*num_dim FP32 values at byte_offset, ready for reading.
    pub unsafe fn posterior_synced(
        &self,
        pointer: u64,
        byte_offset: usize,
        device: i32,
        rows: usize,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<DevicePosterior, String> {
        let synced = self.clone().ensure_sync().map_err(|e| e.to_string())?;
        unsafe { synced.device_posterior(pointer, byte_offset, device, rows, params, flags) }
    }

    /// Evaluate contiguous FP32 device queries. Training observations must
    /// already be synced on the ENN; query tensors, posterior arrays, and draws
    /// stay on-device.
    ///
    /// # Safety
    /// pointer is a retained CUDA allocation (device 2), MTLBuffer (device 8),
    /// or WebGPU handle / linear-memory pointer (device 15) covering
    /// rows*num_dim FP32 values at byte_offset, ready for reading.
    pub unsafe fn device_posterior(
        &self,
        pointer: u64,
        byte_offset: usize,
        device: i32,
        rows: usize,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<DevicePosterior, String> {
        #[cfg(not(any(
            all(target_os = "macos", feature = "metal"),
            all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
            target_arch = "wasm32"
        )))]
        {
            let _ = (pointer, byte_offset, device, rows, params, flags);
            Err("device posterior requires a compiled CUDA, Metal, or WebGPU backend".into())
        }
        #[cfg(any(
            all(target_os = "macos", feature = "metal"),
            all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
            target_arch = "wasm32"
        ))]
        {
            let ctx = prepare_inputs(self, rows, params, flags)?;
            let storage = unsafe {
                eval_storage(
                    self,
                    &ctx,
                    pointer,
                    byte_offset,
                    device,
                    rows,
                    params,
                    flags,
                )?
            };
            Ok(Posterior {
                storage,
                rows,
                metrics: self.num_metrics(),
            })
        }
    }
}

#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
    target_arch = "wasm32"
))]
struct HostInputs<'a> {
    index: &'a crate::index::ENNIndex,
    y: Vec<f32>,
    var: Option<Vec<f32>>,
    scales: Vec<f32>,
    k: usize,
    skip: usize,
}

#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
    target_arch = "wasm32"
))]
fn prepare_inputs<'a>(
    enn: &'a ENN,
    rows: usize,
    params: &ENNParams,
    flags: &PosteriorFlags,
) -> Result<HostInputs<'a>, String> {
    if enn.scale_x || enn.bounded_outputs() {
        return Err(
            "device posterior currently requires scale_x=false and unbounded outputs".into(),
        );
    }
    if enn.uncertainty_law() != baux::semantics::neighbor::UncertaintyLaw::InversePrecision
        || enn.geometry() != baux::semantics::neighbor::DistanceMetric::Euclidean
        || flags.adaptive_neighbors
        || enn.stiefel.is_some()
        || enn.affine.is_some()
    {
        return Err(
            "device posterior requires Euclidean InversePrecision posterior without adaptive or codomain transforms"
                .into(),
        );
    }
    if enn.num_obs() == 0 || rows == 0 {
        return Err("device posterior requires observations and queries".into());
    }
    let skip = usize::from(flags.exclude_nearest);
    let k = (params.k_neighbors as usize).min(enn.num_obs().saturating_sub(skip));
    if k == 0 {
        return Err("no neighbors remain after exclusion".into());
    }
    if enn.backend.index_stale() {
        return Err("device posterior requires synced index; call ensure_sync() first".into());
    }
    let index = enn
        .backend
        .memory_index()
        .ok_or("device posterior requires in-memory observations")?;
    let outcomes = enn
        .y_opt()
        .ok_or("device posterior requires in-memory outcomes")?;
    let y = crate::knn::flatten_f32(&outcomes);
    let var = enn
        .backend
        .memory_yvar()
        .as_ref()
        .map(crate::knn::flatten_f32);
    let scales = enn
        .output_scale()
        .iter()
        .map(|&v| v as f32)
        .collect::<Vec<_>>();
    Ok(HostInputs {
        index,
        y,
        var,
        scales,
        k,
        skip,
    })
}

#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
    target_arch = "wasm32"
))]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_storage(
    enn: &ENN,
    ctx: &HostInputs<'_>,
    pointer: u64,
    byte_offset: usize,
    device: i32,
    rows: usize,
    params: &ENNParams,
    flags: &PosteriorFlags,
) -> Result<Storage, String> {
    match (&*ctx.index.inner, device) {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        (KnnBackend::Metal(inner), 8) => Ok(Storage::Metal(unsafe {
            inner
                .lock()
                .map_err(|_| "Metal index lock poisoned")?
                .device_posterior(
                    pointer,
                    byte_offset,
                    rows,
                    &ctx.y,
                    ctx.var.as_deref(),
                    &ctx.scales,
                    ctx.k,
                    ctx.skip,
                    params.epistemic_scale as f32,
                    params.aleatoric_scale as f32,
                    flags.observation_noise,
                )?
        })),
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
        (KnnBackend::Cuda(inner), 2) => {
            let spec = baux_cuda::WeightedSpec {
                metrics: enn.num_metrics(),
                input_k: ctx.k + ctx.skip,
                used_k: ctx.k,
                skip: ctx.skip,
                epistemic_scale: params.epistemic_scale as f32,
                aleatoric_scale: params.aleatoric_scale as f32,
                epsilon: crate::error::EPS_VAR as f32,
                observation_noise: flags.observation_noise,
            };
            Ok(Storage::Cuda(unsafe {
                inner
                    .lock()
                    .map_err(|_| "CUDA index lock poisoned")?
                    .inner
                    .device_posterior(
                        pointer
                            .checked_add(byte_offset as u64)
                            .ok_or("query offset overflow")?,
                        rows,
                        &ctx.y,
                        ctx.var.as_deref(),
                        &ctx.scales,
                        spec,
                    )?
            }))
        }
        #[cfg(target_arch = "wasm32")]
        (KnnBackend::WebGpu(inner), crate::webgpu::WEBGPU_DEVICE) => unsafe {
            eval_webgpu(enn, ctx, inner, pointer, byte_offset, rows, params, flags)
        },
        _ => {
            let _ = enn;
            Err("device queries must match an explicit CUDA, Metal, or WebGPU ENN index".into())
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_webgpu(
    enn: &ENN,
    ctx: &HostInputs<'_>,
    inner: &std::sync::Mutex<crate::webgpu::WebGpuIndex>,
    pointer: u64,
    byte_offset: usize,
    rows: usize,
    params: &ENNParams,
    flags: &PosteriorFlags,
) -> Result<Storage, String> {
    let query_elems = rows
        .checked_mul(enn.num_dim())
        .ok_or("WebGPU query size overflow")?;
    let query_bytes = query_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or("WebGPU query byte size overflow")?;
    if pointer == 0
        || (byte_offset as u64)
            .checked_add(query_bytes as u64)
            .is_none()
    {
        return Err("invalid WebGPU query pointer".into());
    }
    let queries_f32 = unsafe { read_queries(pointer, byte_offset, query_elems)? };
    let guard = inner.lock().map_err(|_| "WebGPU index lock poisoned")?;
    let (distances, ids) = guard.raw_topk(&queries_f32, rows, ctx.k + ctx.skip)?;
    let spec = crate::webgpu::PosteriorKernelSpec {
        queries: rows,
        n: guard.len(),
        metrics: enn.num_metrics(),
        input_k: ctx.k + ctx.skip,
        k: ctx.k,
        skip: ctx.skip,
        epistemic_scale: params.epistemic_scale as f32,
        aleatoric_scale: params.aleatoric_scale as f32,
        epsilon: crate::error::EPS_VAR as f32,
        observation_noise: flags.observation_noise,
    };
    Ok(Storage::WebGpu(crate::webgpu::eval_posterior(
        spec,
        &distances,
        &ids,
        &ctx.y,
        ctx.var.as_deref(),
        &ctx.scales,
        crate::Device::WebGpu,
    )?))
}

#[cfg(target_arch = "wasm32")]
unsafe fn read_queries(
    pointer: u64,
    byte_offset: usize,
    query_elems: usize,
) -> Result<Vec<f32>, String> {
    let mut buf = vec![0.0f32; query_elems];
    let read_handle_ok = if byte_offset == 0 {
        u32::try_from(pointer)
            .ok()
            .filter(|&h| h != 0)
            .is_some_and(|h| crate::webgpu::read_buffer(h, &mut buf).is_ok())
    } else {
        false
    };
    if !read_handle_ok {
        if !crate::webgpu::is_available() {
            return Err("WebGPU runtime bridge is unavailable".into());
        }
        let addr = pointer
            .checked_add(byte_offset as u64)
            .ok_or("WebGPU query offset overflow")?;
        if addr <= 0x1000 || (addr % std::mem::align_of::<f32>() as u64) != 0 {
            return Err("invalid WebGPU buffer handle or unaligned query pointer".into());
        }
        let ptr = usize::try_from(addr).map_err(|_| "WebGPU pointer out of range")? as *const f32;
        let src = unsafe { std::slice::from_raw_parts(ptr, query_elems) };
        buf.copy_from_slice(src);
    }
    Ok(buf)
}

impl Posterior {
    pub fn device(&self) -> i32 {
        match self.storage {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Storage::Metal(_) => 8,
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Storage::Cuda(_) => 2,
            #[cfg(target_arch = "wasm32")]
            Storage::WebGpu(_) => crate::webgpu::WEBGPU_DEVICE,
        }
    }
    pub fn pointer(&self, _error: bool) -> u64 {
        match self.storage {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Storage::Metal(ref value) => {
                use metal::foreign_types::ForeignType;
                if _error {
                    value.errors.as_ptr() as u64
                } else {
                    value.means.as_ptr() as u64
                }
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Storage::Cuda(ref value) => value.pointer(_error),
            #[cfg(target_arch = "wasm32")]
            Storage::WebGpu(ref value) => {
                if _error {
                    value.errors.as_ptr() as u64
                } else {
                    value.means.as_ptr() as u64
                }
            }
        }
    }
    pub fn draw(&self, _seeds: &[u64]) -> Result<PosteriorDraw, String> {
        match self.storage {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Storage::Metal(ref value) => value.draw(_seeds).map(PosteriorDraw::Metal),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Storage::Cuda(ref value) => value.draw(_seeds).map(PosteriorDraw::Cuda),
            #[cfg(target_arch = "wasm32")]
            Storage::WebGpu(ref value) => value.draw(_seeds).map(PosteriorDraw::WebGpu),
        }
    }
}

impl PosteriorDraw {
    pub fn pointer(&self) -> u64 {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(value) => {
                use metal::foreign_types::ForeignType;
                value.as_ptr() as u64
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(value) => value.pointer(),
            #[cfg(target_arch = "wasm32")]
            Self::WebGpu(value) => value.as_ptr() as u64,
            #[cfg(not(any(
                all(target_os = "macos", feature = "metal"),
                all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
                target_arch = "wasm32"
            )))]
            Self::Unavailable => 0,
        }
    }
    pub fn bits(&self) -> u8 {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(_) => 32,
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda(_) => 64,
            #[cfg(target_arch = "wasm32")]
            Self::WebGpu(_) => 32,
            #[cfg(not(any(
                all(target_os = "macos", feature = "metal"),
                all(target_os = "linux", target_arch = "x86_64", feature = "cuda"),
                target_arch = "wasm32"
            )))]
            Self::Unavailable => 32,
        }
    }
}
