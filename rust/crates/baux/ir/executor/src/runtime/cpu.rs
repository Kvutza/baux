use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::{BoundStep, PersistentMap, StorageRef, Target, resolve_plan};
use crate::cpu::eval_kernel;
use crate::plan::{CompiledPlan, PlanOp, PlanStep};
use crate::uop::{Access, DType, KernelSpec, TileSchedule};
use semantics::arena::{ARENA_ALIGN, ArenaPlan};

pub use semantics::half::{decode_half, encode_half};

fn slice_bytes<'a>(
    store: StorageRef,
    arena: &'a [u8],
    persistent: &'a [u8],
) -> Result<&'a [u8], String> {
    let (buf, off, len) = match store {
        StorageRef::Persistent { offset, bytes } => (persistent, offset as usize, bytes as usize),
        StorageRef::Scratch { offset, bytes, .. } => (arena, offset as usize, bytes as usize),
    };
    let end = off
        .checked_add(len)
        .ok_or_else(|| String::from("storage slice overflow"))?;
    buf.get(off..end)
        .ok_or_else(|| format!("storage span {off}..{end} exceeds buffer len {}", buf.len()))
}

fn slice_mut<'a>(
    store: StorageRef,
    arena: &'a mut [u8],
    persistent: &'a mut [u8],
) -> Result<&'a mut [u8], String> {
    let (buf, off, len) = match store {
        StorageRef::Persistent { offset, bytes } => (persistent, offset as usize, bytes as usize),
        StorageRef::Scratch { offset, bytes, .. } => (arena, offset as usize, bytes as usize),
    };
    let end = off
        .checked_add(len)
        .ok_or_else(|| String::from("storage slice overflow"))?;
    let total = buf.len();
    buf.get_mut(off..end)
        .ok_or_else(|| format!("storage span {off}..{end} exceeds buffer len {total}"))
}

fn load_f32(raw: &[u8], dtype: DType) -> Result<Vec<f32>, String> {
    match dtype {
        DType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        DType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| decode_half(u16::from_le_bytes(c)))
            .collect()),
        DType::Bf16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
            .collect()),
        DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 | DType::U32 | DType::I32 => {
            Err(format!("unsupported float buffer dtype {dtype:?} on Cpu"))
        }
    }
}

fn load_u32(raw: &[u8]) -> Vec<u32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn store_f32(vals: &[f32], dtype: DType, dst: &mut [u8]) -> Result<(), String> {
    match dtype {
        DType::F32 => {
            if dst.len() < vals.len() * 4 {
                return Err(format!(
                    "f32 output buffer too small: {} < {}",
                    dst.len(),
                    vals.len() * 4
                ));
            }
            for (i, &v) in vals.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        DType::F16 => {
            if dst.len() < vals.len() * 2 {
                return Err(format!(
                    "f16 output buffer too small: {} < {}",
                    dst.len(),
                    vals.len() * 2
                ));
            }
            for (i, &v) in vals.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].copy_from_slice(&encode_half(v).to_le_bytes());
            }
            Ok(())
        }
        DType::Bf16 => {
            if dst.len() < vals.len() * 2 {
                return Err(format!(
                    "bf16 output buffer too small: {} < {}",
                    dst.len(),
                    vals.len() * 2
                ));
            }
            for (i, &v) in vals.iter().enumerate() {
                let bits = v.to_bits();
                let bf = if v.is_nan() {
                    ((bits >> 16) as u16) | 0x0040
                } else {
                    let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                    (round >> 16) as u16
                };
                dst[i * 2..(i + 1) * 2].copy_from_slice(&bf.to_le_bytes());
            }
            Ok(())
        }
        DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 | DType::U32 | DType::I32 => {
            Err(format!("cannot store f32 values into {dtype:?}"))
        }
    }
}

/// `#![no_std]` CPU reference target interpreting [`CompiledPlan`] through
/// `crate::cpu::eval_kernel`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cpu;

fn run_cpu(
    steps: &[PlanStep],
    prep: &[BoundStep],
    arena: &mut [u8],
    persistent: &mut [u8],
    kernels: &[KernelSpec],
) -> Result<(), String> {
    for (step, bound) in steps.iter().zip(prep.iter()) {
        match (&step.op, bound) {
            (PlanOp::Kernel { dims, scalars, .. }, BoundStep::Kernel { spec_idx, refs }) => {
                let spec = &kernels[*spec_idx];
                let mut f32_bufs: Vec<Vec<f32>> = Vec::with_capacity(spec.bufs.len());
                let mut u32_bufs: Vec<Vec<u32>> = Vec::with_capacity(spec.bufs.len());
                for (bp, &store) in spec.bufs.iter().zip(refs.iter()) {
                    let raw = slice_bytes(store, arena, persistent)?;
                    match bp.dtype {
                        DType::F32 | DType::F16 | DType::Bf16 => {
                            f32_bufs.push(load_f32(raw, bp.dtype)?);
                            u32_bufs.push(Vec::new());
                        }
                        DType::U32 | DType::I32 => {
                            f32_bufs.push(Vec::new());
                            u32_bufs.push(load_u32(raw));
                        }
                        DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => {
                            return Err(format!(
                                "Cpu target does not execute {:?} buffers",
                                bp.dtype
                            ));
                        }
                    }
                }
                eval_kernel(spec, dims, scalars, &mut f32_bufs, &u32_bufs)?;
                for ((bp, &store), vals) in spec.bufs.iter().zip(refs.iter()).zip(f32_bufs.iter()) {
                    if matches!(bp.access, Access::Write | Access::ReadWrite) {
                        let dst = slice_mut(store, arena, persistent)?;
                        match bp.dtype {
                            // Integer outputs were evaluated in the f32
                            // working set (exact integral values); truncate
                            // back to words, matching Metal `uint(float)`.
                            DType::U32 | DType::I32 => {
                                if dst.len() < vals.len() * 4 {
                                    return Err(format!(
                                        "u32 output buffer too small: {} < {}",
                                        dst.len(),
                                        vals.len() * 4
                                    ));
                                }
                                for (j, &v) in vals.iter().enumerate() {
                                    let w = v as u32;
                                    dst[j * 4..(j + 1) * 4].copy_from_slice(&w.to_le_bytes());
                                }
                            }
                            _ => store_f32(vals, bp.dtype, dst)?,
                        }
                    }
                }
            }
            (PlanOp::Repeat { trips, body, .. }, BoundStep::Repeat { body: b_body, .. }) => {
                for _ in 0..*trips {
                    run_cpu(body, b_body, arena, persistent, kernels)?;
                }
            }
            _ => return Err(format!("Cpu target does not support op {:?}", step.op)),
        }
    }
    Ok(())
}

impl Target for Cpu {
    type Arena = Vec<u8>;
    type Persistent = Vec<u8>;
    type Kernel = KernelSpec;
    type Prepared = Vec<BoundStep>;
    type Err = String;

    fn allocate_arena(&self, plan: &ArenaPlan) -> Result<Self::Arena, Self::Err> {
        let (_, _, total) = plan.lane_bases();
        Ok(vec![0u8; total as usize])
    }

    fn allocate_persistent(&self, bytes: u64) -> Result<Self::Persistent, Self::Err> {
        Ok(vec![0u8; (bytes.max(ARENA_ALIGN)) as usize])
    }

    fn compile_kernel(
        &self,
        spec: &KernelSpec,
        sched: TileSchedule,
    ) -> Result<Self::Kernel, Self::Err> {
        let mut cloned = spec.clone();
        cloned.schedule = sched.keep_hint(spec.schedule.hint);
        cloned.validate()?;
        Ok(cloned)
    }

    fn prepare_plan(
        &self,
        plan: &CompiledPlan,
        pmap: &PersistentMap,
        _arena: &Self::Arena,
        _persistent: &Self::Persistent,
        kernels: &[Self::Kernel],
    ) -> Result<Self::Prepared, Self::Err> {
        let refs: Vec<&KernelSpec> = kernels.iter().collect();
        resolve_plan(plan, pmap, &refs)
    }

    fn run_prefix(
        &self,
        plan: &CompiledPlan,
        arena: &mut Self::Arena,
        persistent: &mut Self::Persistent,
        kernels: &[Self::Kernel],
        prep: &mut Self::Prepared,
        steps: usize,
    ) -> Result<(), Self::Err> {
        if steps > plan.steps.len() || steps > prep.len() {
            return Err(format!(
                "Cpu run_prefix steps {steps} exceeds plan len {}",
                plan.steps.len()
            ));
        }
        run_cpu(
            &plan.steps[..steps],
            &prep[..steps],
            arena,
            persistent,
            kernels,
        )
    }

    fn read_persistent(
        &self,
        persistent: &Self::Persistent,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Self::Err> {
        let start = offset as usize;
        let end = start
            .checked_add(dst.len())
            .ok_or_else(|| String::from("persistent read overflow"))?;
        let src = persistent.get(start..end).ok_or_else(|| {
            format!(
                "read {start}..{end} exceeds persistent len {}",
                persistent.len()
            )
        })?;
        dst.copy_from_slice(src);
        Ok(())
    }

    fn write_persistent(
        &self,
        persistent: &mut Self::Persistent,
        offset: u64,
        src: &[u8],
    ) -> Result<(), Self::Err> {
        let start = offset as usize;
        let end = start
            .checked_add(src.len())
            .ok_or_else(|| String::from("persistent write overflow"))?;
        let total = persistent.len();
        let dst = persistent
            .get_mut(start..end)
            .ok_or_else(|| format!("write {start}..{end} exceeds persistent len {total}"))?;
        dst.copy_from_slice(src);
        Ok(())
    }
}
