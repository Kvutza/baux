use std::sync::Arc;

use baux_ir::cpu;
use baux_ir::tileir::TileIrVersion;
use baux_ir::uop::{Access, DType, KernelSpec};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use half::f16;

use super::bits::{decode_bf16_bits, encode_bf16_bits, max_diff};
use super::module::TileModule;
use crate::capture::{CudaResult, cuda_error, read_prefix, upload};

enum DevBuf {
    F32(DeviceBuffer<f32>),
    F16(DeviceBuffer<u16>),
    Bf16(DeviceBuffer<u16>),
    U32(DeviceBuffer<u32>),
}

impl DevBuf {
    fn ptr(&self) -> u64 {
        match self {
            Self::F32(b) => b.cu_deviceptr(),
            Self::F16(b) | Self::Bf16(b) => b.cu_deviceptr(),
            Self::U32(b) => b.cu_deviceptr(),
        }
    }
}

fn quantize_bufs(spec: &KernelSpec, bufs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut init_bufs = Vec::with_capacity(spec.bufs.len());
    for (b, data) in spec.bufs.iter().zip(bufs) {
        let q = match b.dtype {
            DType::F16 => data.iter().map(|&v| f16::from_f32(v).to_f32()).collect(),
            DType::Bf16 => data
                .iter()
                .map(|&v| decode_bf16_bits(encode_bf16_bits(v)))
                .collect(),
            _ => data.clone(),
        };
        init_bufs.push(q);
    }
    init_bufs
}

fn upload_bufs(
    stream: &CudaStream,
    spec: &KernelSpec,
    init_bufs: &[Vec<f32>],
    u32s: &[Vec<u32>],
) -> CudaResult<Vec<DevBuf>> {
    let mut dev_bufs = Vec::with_capacity(spec.bufs.len());
    for (idx, (b, data)) in spec.bufs.iter().zip(init_bufs).enumerate() {
        let db = match b.dtype {
            DType::F32 => DevBuf::F32(upload(stream, data)?),
            DType::F16 => {
                let bits: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                DevBuf::F16(upload(stream, &bits)?)
            }
            DType::Bf16 => {
                let bits: Vec<u16> = data.iter().map(|&v| encode_bf16_bits(v)).collect();
                DevBuf::Bf16(upload(stream, &bits)?)
            }
            DType::U32 | DType::I32 => DevBuf::U32(upload(stream, &u32s[idx])?),
            other => {
                return Err(format!(
                    "tile-parity {}: unsupported buffer dtype {other:?} for '{}'",
                    spec.name, b.name
                ));
            }
        };
        dev_bufs.push(db);
    }
    Ok(dev_bufs)
}

fn verify_bufs(
    stream: &CudaStream,
    spec: &KernelSpec,
    dev_bufs: &[DevBuf],
    cpu_bufs: &[Vec<f32>],
) -> CudaResult<f32> {
    let mut max_err = 0.0f32;
    for (idx, b) in spec.bufs.iter().enumerate() {
        if !matches!(b.access, Access::Write | Access::ReadWrite) {
            continue;
        }
        let want = &cpu_bufs[idx];
        let got = match &dev_bufs[idx] {
            DevBuf::F32(db) => read_prefix(db, stream, want.len())?,
            DevBuf::F16(db) => read_prefix(db, stream, want.len())?
                .into_iter()
                .map(|bits| f16::from_bits(bits).to_f32())
                .collect(),
            DevBuf::Bf16(db) => read_prefix(db, stream, want.len())?
                .into_iter()
                .map(decode_bf16_bits)
                .collect(),
            DevBuf::U32(_) => {
                return Err(format!(
                    "tile-parity {}: unexpected writable integer buffer '{}'",
                    spec.name, b.name
                ));
            }
        };
        let label = format!("{}/{}", spec.name, b.name);
        max_err = max_err.max(max_diff(&got, want, &label)?);
    }
    Ok(max_err)
}

pub(super) struct ParityCtx<'a> {
    pub(super) ctx: &'a Arc<CudaContext>,
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) ver: TileIrVersion,
    pub(super) passed: usize,
}

impl ParityCtx<'_> {
    pub(super) fn check_spec(
        &mut self,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        bufs: &[Vec<f32>],
        tol: f32,
    ) -> CudaResult<()> {
        let u32s = vec![Vec::<u32>::new(); spec.bufs.len()];
        self.check_u32(spec, env, scalars, bufs, &u32s, tol)
    }

    pub(super) fn check_u32(
        &mut self,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        bufs: &[Vec<f32>],
        u32s: &[Vec<u32>],
        tol: f32,
    ) -> CudaResult<()> {
        if bufs.len() != spec.bufs.len() || u32s.len() != spec.bufs.len() {
            return Err(format!(
                "tile-parity {}: expected {} buffers, got f={} u={}",
                spec.name,
                spec.bufs.len(),
                bufs.len(),
                u32s.len(),
            ));
        }
        let module = TileModule::from_spec(self.ctx.clone(), spec, self.ver)?;
        let (regs, smem, local) = module.audit_func(spec.name)?;
        if local > 0 {
            return Err(format!(
                "tile-parity {}: local spill {local} B > 0",
                spec.name
            ));
        }

        let init_bufs = quantize_bufs(spec, bufs);
        let mut cpu_bufs = init_bufs.clone();
        cpu::eval_kernel(spec, env, scalars, &mut cpu_bufs, u32s)?;
        let dev_bufs = upload_bufs(self.stream, spec, &init_bufs, u32s)?;
        let ptrs: Vec<u64> = dev_bufs.iter().map(DevBuf::ptr).collect();
        module.launch(self.stream, spec, env, scalars, &ptrs)?;
        self.stream.synchronize().map_err(cuda_error)?;

        let max_err = verify_bufs(self.stream, spec, &dev_bufs, &cpu_bufs)?;
        if max_err > tol {
            return Err(format!(
                "tile-parity {} failed: max_err={max_err:.3e} > tol={tol:.3e}",
                spec.name
            ));
        }
        println!(
            "tile-parity {:22} regs={regs:3} smem={smem:6}B local={local}B max_err={max_err:.3e} ok",
            spec.name
        );
        self.passed += 1;
        Ok(())
    }
}
