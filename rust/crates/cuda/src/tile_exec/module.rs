use std::ffi::{CString, c_void};
use std::sync::Arc;

use baux_ir::tileir::{self, TileIrVersion, supports_tileir};
use baux_ir::uop::{DType, Dim, KernelSpec, Program};
use cuda_core::{CudaContext, CudaStream, IntoResult, sys};

use super::tileiras::{ELF_MAGIC, compile_cubin};
use crate::capture::{CudaResult, cuda_error};

pub(crate) fn device_sm(ctx: &CudaContext) -> CudaResult<(u32, u32, u32)> {
    let (maj_i, min_i) = ctx.compute_capability().map_err(cuda_error)?;
    let maj = u32::try_from(maj_i)
        .map_err(|_| format!("invalid CUDA compute capability major {maj_i}"))?;
    let min = u32::try_from(min_i)
        .map_err(|_| format!("invalid CUDA compute capability minor {min_i}"))?;
    Ok((maj, min, maj * 10 + min))
}

/// Audited CUDA driver `CUmodule` assembled from pure-Rust binary Tile IR.
pub struct TileModule {
    ctx: Arc<CudaContext>,
    module: sys::CUmodule,
    sm: u32,
}

impl TileModule {
    /// Load an ELF `.cubin` image into `ctx` via `cuModuleLoadData`.
    pub fn load_cubin(ctx: Arc<CudaContext>, cubin: &[u8], sm: u32) -> CudaResult<Self> {
        if cubin.len() < ELF_MAGIC.len() || cubin[..ELF_MAGIC.len()] != ELF_MAGIC {
            return Err(format!(
                "invalid cubin image ({} B): expected ELF magic header",
                cubin.len()
            ));
        }
        ctx.bind_to_thread().map_err(cuda_error)?;
        let mut module: sys::CUmodule = std::ptr::null_mut();
        // SAFETY: `ctx` is bound to the calling thread and `cubin` starts with
        // an ELF header describing its exact image bounds.
        unsafe { sys::cuModuleLoadData(&mut module, cubin.as_ptr().cast()) }
            .result()
            .map_err(cuda_error)?;
        Ok(Self { ctx, module, sm })
    }

    /// Lower `spec` directly to binary `.tileir`, assemble to `.cubin` via
    /// `tileiras`, and load into `ctx`.
    pub fn from_spec(
        ctx: Arc<CudaContext>,
        spec: &KernelSpec,
        ver: TileIrVersion,
    ) -> CudaResult<Self> {
        Self::from_aligned(ctx, spec, ver, 1)
    }

    /// Lower `spec` with static power-of-two dimension divisibility `dim_div`
    /// (`{1, 2, 4, 8, 16}`) to unlock Hopper/Blackwell TMA + WGMMA paths.
    pub fn from_aligned(
        ctx: Arc<CudaContext>,
        spec: &KernelSpec,
        ver: TileIrVersion,
        dim_div: u64,
    ) -> CudaResult<Self> {
        let (maj, min, sm) = device_sm(&ctx)?;
        if !supports_tileir(maj, min, ver) {
            return Err(format!(
                "{}: sm_{sm} does not support CUDA Tile IR {}",
                spec.name,
                ver.tag()
            ));
        }
        let bytecode = tileir::emit_aligned(spec, sm, ver, dim_div)?;
        let cubin = compile_cubin(&bytecode, sm)?;
        Self::load_cubin(ctx, &cubin, sm)
    }

    /// Lower every kernel in `prog` to binary `.tileir`, assemble via
    /// `tileiras`, and load into `ctx`.
    pub fn from_prog(
        ctx: Arc<CudaContext>,
        prog: &Program,
        ver: TileIrVersion,
    ) -> CudaResult<Self> {
        let (maj, min, sm) = device_sm(&ctx)?;
        if !supports_tileir(maj, min, ver) {
            return Err(format!(
                "{}: sm_{sm} does not support CUDA Tile IR {}",
                prog.name,
                ver.tag()
            ));
        }
        let bytecode = tileir::emit_binprog(prog, sm, ver)?;
        let cubin = compile_cubin(&bytecode, sm)?;
        Self::load_cubin(ctx, &cubin, sm)
    }

    /// Target architecture code (`10 * major + minor`, e.g., `80`, `90`,
    /// `100`).
    pub const fn sm(&self) -> u32 {
        self.sm
    }

    /// Borrow the owning CUDA context.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Return the underlying CUDA driver module handle.
    pub const fn raw_module(&self) -> sys::CUmodule {
        self.module
    }

    /// Resolve a kernel entry symbol to its raw `CUfunction`.
    pub fn get_func(&self, name: &str) -> CudaResult<sys::CUfunction> {
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        let mut func: sys::CUfunction = std::ptr::null_mut();
        // SAFETY: `self.ctx` is bound, `self.module` is live, and `c_name` is
        // NUL-terminated.
        unsafe { sys::cuModuleGetFunction(&mut func, self.module, c_name.as_ptr()) }
            .result()
            .map_err(cuda_error)?;
        Ok(func)
    }

    /// Resolve kernel `name` and query CUDA driver function attributes
    /// `(func, regs, smem, local)` without rejecting non-zero local spills.
    pub fn func_stats(&self, name: &str) -> CudaResult<(sys::CUfunction, u32, u32, u32)> {
        let func = self.get_func(name)?;
        let mut local_b = 0i32;
        let mut regs = 0i32;
        let mut smem = 0i32;
        // SAFETY: `self.ctx` was bound by `get_func`, `func` belongs to the
        // live `self.module`, and all output pointers are valid stack locals.
        unsafe {
            sys::cuFuncGetAttribute(
                &mut local_b,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                func,
            )
            .result()
            .map_err(cuda_error)?;
            sys::cuFuncGetAttribute(
                &mut regs,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_NUM_REGS,
                func,
            )
            .result()
            .map_err(cuda_error)?;
            sys::cuFuncGetAttribute(
                &mut smem,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                func,
            )
            .result()
            .map_err(cuda_error)?;
        }
        let regs_u =
            u32::try_from(regs).map_err(|_| format!("invalid num_regs {regs} for {name}"))?;
        let smem_u = u32::try_from(smem)
            .map_err(|_| format!("invalid shared_size_bytes {smem} for {name}"))?;
        let local_u = u32::try_from(local_b)
            .map_err(|_| format!("invalid local_size_bytes {local_b} for {name}"))?;
        Ok((func, regs_u, smem_u, local_u))
    }

    /// Audit kernel `name` via CUDA driver function attributes, enforcing the
    /// `0 B` local-memory spill gate and returning `(regs, smem, local)`.
    pub fn audit_func(&self, name: &str) -> CudaResult<(u32, u32, u32)> {
        let (_, regs, smem, local) = self.func_stats(name)?;
        if local > 0 {
            return Err(format!(
                "tileir kernel {name} spilled {local} B local memory (regs={regs}, smem={smem} B)"
            ));
        }
        Ok((regs, smem, local))
    }

    /// Launch a resolved Tile IR `CUfunction` on `stream` with parameter order
    /// `(ptrs: u64, dims: i32, scalars: f32)` and Tile IR fixed launch shape
    /// `block_dim = (1, 1, 1)`, `shared_mem = 0`.
    pub fn launch_func(
        &self,
        func: sys::CUfunction,
        stream: &CudaStream,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        ptrs: &[u64],
    ) -> CudaResult<()> {
        if !Arc::ptr_eq(&self.ctx, stream.context()) {
            return Err(format!(
                "{}: TileModule and CudaStream belong to different contexts",
                spec.name
            ));
        }
        if ptrs.len() != spec.bufs.len() {
            return Err(format!(
                "{}: expected {} buffer ptrs, got {}",
                spec.name,
                spec.bufs.len(),
                ptrs.len()
            ));
        }
        if scalars.len() != spec.scalars.len() {
            return Err(format!(
                "{}: expected {} scalars, got {}",
                spec.name,
                spec.scalars.len(),
                scalars.len()
            ));
        }
        let mut dims: Vec<i32> = Vec::with_capacity(spec.dims.len());
        for &name in &spec.dims {
            let val = Dim::Sym(name).resolve(env)?;
            let val_i = i32::try_from(val)
                .map_err(|_| format!("{}: dim '{name}' ({val}) exceeds i32::MAX", spec.name))?;
            dims.push(val_i);
        }
        for b in &spec.bufs {
            let elems = b.shape.elems_in(&spec.dims, env)?;
            if elems > i32::MAX as usize {
                return Err(format!(
                    "{}: buf '{}' elems ({elems}) exceeds TileIR i32::MAX",
                    spec.name, b.name
                ));
            }
        }
        let (gx, gy, gz) = tileir::tile_grid(spec, env)?;
        let mut dev_ptrs: Vec<u64> = ptrs.to_vec();
        let mut scalar_words: Vec<u32> = spec
            .scalars
            .iter()
            .zip(scalars)
            .map(|(p, v)| match p.dtype {
                DType::U32 => *v as u32,
                DType::I32 => (*v as i32) as u32,
                _ => v.to_bits(),
            })
            .collect();
        let mut params: Vec<*mut c_void> =
            Vec::with_capacity(dev_ptrs.len() + dims.len() + scalar_words.len());
        for ptr in &mut dev_ptrs {
            params.push(std::ptr::from_mut(ptr).cast::<c_void>());
        }
        for d in &mut dims {
            params.push(std::ptr::from_mut(d).cast::<c_void>());
        }
        for s in &mut scalar_words {
            params.push(std::ptr::from_mut(s).cast::<c_void>());
        }
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        // SAFETY: `self.ctx` is bound, `func` belongs to `self.module`,
        // `dev_ptrs`, `dims`, and `scalar_words` outlive `cuLaunchKernel`, and
        // `tileiras` `.cubin` entries launch with `block_dim = (1, 1, 1)` and
        // `shared_mem = 0`.
        unsafe {
            sys::cuLaunchKernel(
                func,
                gx,
                gy,
                gz,
                1,
                1,
                1,
                0,
                stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
        .result()
        .map_err(cuda_error)
    }

    /// Resolve `spec.name` and launch it on `stream` via [`Self::launch_func`].
    pub fn launch(
        &self,
        stream: &CudaStream,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        ptrs: &[u64],
    ) -> CudaResult<()> {
        let func = self.get_func(spec.name)?;
        self.launch_func(func, stream, spec, env, scalars, ptrs)
    }

    /// Lower a unified [`baux_ir::tile::TileGraph`] to binary
    /// `.tileir`, assemble via `tileiras`, and load into `ctx`.
    pub fn from_tgraph(
        ctx: Arc<CudaContext>,
        g: &baux_ir::tile::TileGraph,
        target: baux_ir::tile::TileTarget,
        ver: TileIrVersion,
        env: &[(&str, u32)],
    ) -> CudaResult<Self> {
        let (maj, min, sm) = device_sm(&ctx)?;
        if !supports_tileir(maj, min, ver) {
            return Err(format!("{}: sm_{sm} unsupported on {}", g.name, ver.tag()));
        }
        let bytecode = tileir::emit_tilegraph(g, target, sm, ver, env)?;
        let cubin = compile_cubin(&bytecode, sm)?;
        Self::load_cubin(ctx, &cubin, sm)
    }

    /// Launch a single-tile `TileGraph` entry on `stream` with device pointers
    /// and scalar parameters.
    pub fn launch_tgraph(
        &self,
        stream: &CudaStream,
        name: &str,
        ptrs: &[u64],
        scalars: &[f32],
    ) -> CudaResult<()> {
        let func = self.get_func(name)?;
        let mut dev_ptrs: Vec<u64> = ptrs.to_vec();
        let mut words: Vec<u32> = scalars.iter().map(|&v| v.to_bits()).collect();
        let mut params: Vec<*mut c_void> = Vec::with_capacity(dev_ptrs.len() + words.len());
        for ptr in &mut dev_ptrs {
            params.push(std::ptr::from_mut(ptr).cast::<c_void>());
        }
        for w in &mut words {
            params.push(std::ptr::from_mut(w).cast::<c_void>());
        }
        self.ctx.bind_to_thread().map_err(cuda_error)?;
        // SAFETY: `self.ctx` is bound, `func` belongs to `self.module`,
        // `dev_ptrs` and `words` outlive `cuLaunchKernel`, and Tile IR
        // kernels launch with `block_dim = (1, 1, 1)` and `shared_mem = 0`.
        unsafe {
            sys::cuLaunchKernel(
                func,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        }
        .result()
        .map_err(cuda_error)
    }
}

impl Drop for TileModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = self.ctx.bind_to_thread();
            // SAFETY: `self.module` was loaded via `cuModuleLoadData` on
            // `self.ctx` and is unloaded exactly once on drop.
            unsafe {
                let _ = sys::cuModuleUnload(self.module);
            }
            self.module = std::ptr::null_mut();
        }
    }
}
