use std::collections::HashMap;
use std::sync::Arc;

use ::executor::target::{PersistentMap, Target};
use ::plan::plan::CompiledPlan;
use ::tileir::tileir::{TileIrVersion, supports_tileir};
use ::uop::uop::{KernelSpec, TileSchedule};
use baux_opt::semantics::arena::{ARENA_ALIGN, ArenaPlan};
use baux_opt::semantics::autotune::HardwareProfile;
use baux_opt::semantics::profile::StepProfile;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};

use super::{arena, dag, launch, module, nvtx, tileiras};
use crate::capture::{CudaResult, cuda_error};

/// NVIDIA CUDA TileIR compilation and single-arena FBIP execution [`Target`].
pub struct Cuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    ver: TileIrVersion,
    use_graph: bool,
}

impl Cuda {
    /// Construct a CUDA TileIR target from an existing context, stream, and
    /// negotiated Tile IR version (CUDA graph capture enabled by default).
    pub fn new(ctx: Arc<CudaContext>, stream: Arc<CudaStream>, ver: TileIrVersion) -> Self {
        Self {
            ctx,
            stream,
            ver,
            use_graph: true,
        }
    }

    /// Toggle automatic [`CudaGraph`] capture during `prepare_plan`.
    pub const fn with_graph(mut self, enabled: bool) -> Self {
        self.use_graph = enabled;
        self
    }

    /// Borrow the underlying CUDA stream.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub(super) fn resolve_exec(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &arena::CudaArena,
        persistent: &DeviceBuffer<u8>,
        kernels: &[dag::CudaKernel],
    ) -> CudaResult<Vec<dag::CudaStep>> {
        launch::resolve_exec(plan, pmap, arena, persistent, kernels)
    }

    fn enqueue_prefix(
        &self,
        plan: &CompiledPlan,
        kernels: &[dag::CudaKernel],
        exec: &[dag::CudaStep],
        steps: usize,
    ) -> CudaResult<()> {
        if steps > plan.steps.len() || steps > exec.len() {
            return Err(format!(
                "Cuda enqueue_prefix steps {steps} exceeds plan len {}",
                plan.steps.len()
            ));
        }
        launch::enqueue_slice(&self.stream, &plan.steps[..steps], kernels, &exec[..steps])
    }

    fn enqueue_steps(
        &self,
        plan: &CompiledPlan,
        kernels: &[dag::CudaKernel],
        exec: &[dag::CudaStep],
    ) -> CudaResult<()> {
        self.enqueue_prefix(plan, kernels, exec, plan.steps.len())
    }
}

impl Target for Cuda {
    type Arena = arena::CudaArena;
    type Persistent = DeviceBuffer<u8>;
    type Kernel = dag::CudaKernel;
    type Prepared = launch::CudaExec;
    type Err = String;

    fn allocate_arena(&self, plan: &ArenaPlan) -> Result<Self::Arena, Self::Err> {
        arena::CudaArena::allocate(&self.stream, plan.clone())
    }

    fn allocate_persistent(&self, bytes: u64) -> Result<Self::Persistent, Self::Err> {
        let len = usize::try_from(bytes.max(ARENA_ALIGN))
            .map_err(|_| format!("CUDA persistent size {bytes} B exceeds host usize"))?;
        DeviceBuffer::<u8>::zeroed(&self.stream, len).map_err(cuda_error)
    }

    fn compile_kernel(
        &self,
        spec: &KernelSpec,
        sched: TileSchedule,
    ) -> Result<Self::Kernel, Self::Err> {
        let cands = launch::sched_cands(spec, sched);
        let mut last_err = String::new();
        for cand in cands {
            let mut tuned = spec.clone();
            tuned.schedule = cand.keep_hint(spec.schedule.hint);
            let module = module::TileModule::from_spec(Arc::clone(&self.ctx), &tuned, self.ver)?;
            match module.func_stats(tuned.name) {
                Ok((func, regs, smem, spills)) if spills == 0 => {
                    return Ok(dag::CudaKernel {
                        spec: tuned,
                        module: Some(module),
                        func: Some(func),
                        regs,
                        smem,
                        spills,
                    });
                }
                Ok((_, _, _, spills)) => {
                    last_err = format!("{} spilled {spills} B", tuned.name);
                }
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    fn compile_kernels(
        &self,
        plan: &CompiledPlan,
        specs: &[(KernelSpec, TileSchedule)],
    ) -> Result<Vec<Self::Kernel>, Self::Err> {
        let (maj, min, sm) = module::device_sm(&self.ctx)?;
        if !supports_tileir(maj, min, self.ver) {
            return Err(format!(
                "sm_{sm} does not support CUDA Tile IR {}",
                self.ver.tag()
            ));
        }
        let mut masks = vec![0u32; specs.len()];
        let mut used = vec![false; specs.len()];
        launch::spec_masks(&plan.steps, specs, &mut masks, &mut used);
        let active = launch::emit_active(specs, &masks, &used, sm, self.ver)?;
        let batch: Vec<(u32, &[u8])> = active.iter().map(|(_, _, c)| (sm, c.as_slice())).collect();
        let (cubins, _, _) = tileiras::assemble_batch(&batch);
        let mut out: Vec<dag::CudaKernel> = specs
            .iter()
            .map(|(spec, _)| dag::CudaKernel {
                spec: spec.clone(),
                module: None,
                func: None,
                regs: 0,
                smem: 0,
                spills: 0,
            })
            .collect();
        for ((si, ks, _), res) in active.into_iter().zip(cubins) {
            let loaded = res
                .and_then(|cubin| module::TileModule::load_cubin(Arc::clone(&self.ctx), &cubin, sm))
                .and_then(|module| {
                    let (func, regs, smem, local) = module.func_stats(ks.name)?;
                    if local == 0 {
                        Ok(dag::CudaKernel {
                            spec: ks,
                            module: Some(module),
                            func: Some(func),
                            regs,
                            smem,
                            spills: local,
                        })
                    } else {
                        Err(format!("{} spilled {local} B", ks.name))
                    }
                });
            out[si] = match loaded {
                Ok(kernel) => kernel,
                Err(_) => {
                    let (spec, sched) = &specs[si];
                    self.compile_kernel(spec, *sched)?
                }
            };
        }
        Ok(out)
    }

    fn prepare_plan(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &Self::Arena,
        persistent: &Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<Self::Prepared, Self::Err> {
        let steps = self.resolve_exec(plan, pmap, arena, persistent, kernels)?;
        let graph = if self.use_graph && !steps.is_empty() && !self.stream.cu_stream().is_null() {
            Some(launch::capture_slice(
                &self.ctx,
                &self.stream,
                &plan.steps,
                kernels,
                &steps,
            )?)
        } else {
            None
        };
        Ok(launch::CudaExec {
            steps,
            graph,
            prefix_graphs: HashMap::new(),
        })
    }

    fn run_plan(
        &self,
        plan: &CompiledPlan,
        _arena: &mut Self::Arena,
        _persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
    ) -> Result<(), Self::Err> {
        let _g = nvtx::range("baux.step");
        if let Some(ref graph) = prep.graph {
            graph.launch()?;
        } else {
            self.enqueue_steps(plan, kernels, &prep.steps)?;
        }
        self.stream.synchronize().map_err(cuda_error)
    }

    fn profile_plan(
        &self,
        plan: &CompiledPlan,
        _arena: &mut Self::Arena,
        _persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
    ) -> Result<StepProfile, Self::Err> {
        let (_, _, sm) = module::device_sm(&self.ctx)?;
        let hw = match sm {
            100.. => HardwareProfile::CudaSm100a,
            90 => HardwareProfile::CudaSm90a,
            _ => HardwareProfile::CudaSm80,
        };
        launch::event_profile(&self.stream, &plan.steps, kernels, &prep.steps)
            .map(|p| p.with_caps(hw.caps()))
    }

    fn run_prefix(
        &self,
        plan: &CompiledPlan,
        _arena: &mut Self::Arena,
        _persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
        steps: usize,
    ) -> Result<(), Self::Err> {
        if steps > plan.steps.len() || steps > prep.steps.len() {
            return Err(format!(
                "Cuda run_prefix steps {steps} exceeds plan len {}",
                plan.steps.len()
            ));
        }
        if self.use_graph && steps > 0 && !self.stream.cu_stream().is_null() {
            if !prep.prefix_graphs.contains_key(&steps) {
                let g = launch::capture_slice(
                    &self.ctx,
                    &self.stream,
                    &plan.steps[..steps],
                    kernels,
                    &prep.steps[..steps],
                )?;
                prep.prefix_graphs.insert(steps, g);
            }
            prep.prefix_graphs[&steps].launch()?;
        } else {
            self.enqueue_prefix(plan, kernels, &prep.steps, steps)?;
        }
        self.stream.synchronize().map_err(cuda_error)
    }

    fn execute(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<(), Self::Err> {
        let steps = self.resolve_exec(plan, pmap, arena, persistent, kernels)?;
        self.enqueue_steps(plan, kernels, &steps)?;
        self.stream.synchronize().map_err(cuda_error)
    }

    fn read_persistent(
        &self,
        persistent: &Self::Persistent,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Self::Err> {
        if dst.is_empty() {
            return Ok(());
        }
        let len = dst.len() as u64;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| String::from("CUDA persistent read overflow"))?;
        let cap = persistent.num_bytes() as u64;
        if end > cap {
            return Err(format!(
                "CUDA persistent read {offset}..{end} exceeds capacity {cap}"
            ));
        }
        let src_ptr = persistent
            .cu_deviceptr()
            .checked_add(offset)
            .ok_or_else(|| String::from("CUDA persistent pointer overflow"))?;
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        // SAFETY: `offset..end` lies strictly inside `persistent`, `dst` is
        // valid writable host memory of `dst.len()` bytes, and `synchronize()`
        // finishes before returning.
        let enqueued = unsafe {
            cuda_core::simt::memory::memcpy_dtoh_async(
                dst.as_mut_ptr(),
                src_ptr,
                dst.len(),
                self.stream.cu_stream(),
            )
            .map_err(cuda_error)
        };
        let synced = self.stream.synchronize().map_err(cuda_error);
        enqueued?;
        synced
    }

    fn write_persistent(
        &self,
        persistent: &mut Self::Persistent,
        offset: u64,
        src: &[u8],
    ) -> Result<(), Self::Err> {
        if src.is_empty() {
            return Ok(());
        }
        let len = src.len() as u64;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| String::from("CUDA persistent write overflow"))?;
        let cap = persistent.num_bytes() as u64;
        if end > cap {
            return Err(format!(
                "CUDA persistent write {offset}..{end} exceeds capacity {cap}"
            ));
        }
        let dst_ptr = persistent
            .cu_deviceptr()
            .checked_add(offset)
            .ok_or_else(|| String::from("CUDA persistent pointer overflow"))?;
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        // SAFETY: `offset..end` lies strictly inside `persistent`, `src` stays
        // alive and immutable until `synchronize()` completes.
        let enqueued = unsafe {
            cuda_core::simt::memory::memcpy_htod_async(
                dst_ptr,
                src.as_ptr(),
                src.len(),
                self.stream.cu_stream(),
            )
            .map_err(cuda_error)
        };
        let synced = self.stream.synchronize().map_err(cuda_error);
        enqueued?;
        synced
    }
}
