//! Pre-baked flat Apple Metal 4 dispatch plan avoiding per-step shape
//! resolution, argument packing, and slot-table lookups.

use metal::{Buffer, BufferRef, MTLCommandBufferStatus, MTLSize};

use super::cache::{CompiledKernel, MetalArena};
use ::executor::target::{self as target_m, BoundStep};
use ::msl::metal as metal_m;
use ::plan::plan::{PlanOp, PlanStep};
use baux::apple_gpu;

#[derive(Clone, Copy)]
enum BufLoc {
    Arena(u64),
    Persistent(u64),
}

pub(super) struct FlatStep {
    spec_idx: usize,
    grid: metal_m::Launch,
    words: Vec<u32>,
    bufs: Vec<BufLoc>,
    barrier: bool,
}

pub struct MetalPrep {
    pub(super) bound: Vec<BoundStep>,
    pub(super) flat: Vec<FlatStep>,
    pub(super) prefix_end: Vec<usize>,
}

pub(super) fn bake_flat(
    steps: &[PlanStep],
    bound: &[BoundStep],
    arena: &MetalArena,
    pers_len: u64,
    kernels: &[CompiledKernel],
    out: &mut Vec<FlatStep>,
) -> Result<(), String> {
    for (step, b) in steps.iter().zip(bound.iter()) {
        match (&step.op, b) {
            (
                PlanOp::Kernel { dims, scalars, .. },
                BoundStep::Kernel {
                    spec_idx,
                    refs: brefs,
                },
            ) => {
                let spec = &kernels[*spec_idx].spec;
                let grid = metal_m::launch(spec, dims)?;
                let words = metal_m::arg_words(spec, dims, scalars)?;
                let mut bufs = Vec::with_capacity(brefs.len());
                for (param, &store) in spec.bufs.iter().zip(brefs.iter()) {
                    let need = u64::try_from(param.shape.elems_in(&spec.dims, dims)?)
                        .map_err(|e| e.to_string())?
                        .saturating_mul(u64::from(param.dtype.bytes()));
                    match store {
                        target_m::StorageRef::Scratch { slot, .. } => {
                            let (off, cap) = arena
                                .slot_info(slot)
                                .ok_or_else(|| format!("{}: unknown slot {slot}", spec.name))?;
                            if need > cap {
                                return Err(format!("{}: buf needs {need}B > {cap}B", spec.name));
                            }
                            bufs.push(BufLoc::Arena(off));
                        }
                        target_m::StorageRef::Persistent { offset, .. } => {
                            if offset.saturating_add(need) > pers_len {
                                return Err(format!("{}: persistent overflow", spec.name));
                            }
                            bufs.push(BufLoc::Persistent(offset));
                        }
                    }
                }
                out.push(FlatStep {
                    spec_idx: *spec_idx,
                    grid,
                    words,
                    bufs,
                    barrier: step.barrier,
                });
            }
            (PlanOp::Repeat { trips, body, .. }, BoundStep::Repeat { body: b_body, .. }) => {
                for _ in 0..*trips {
                    bake_flat(body, b_body, arena, pers_len, kernels, out)?;
                }
            }
            _ => return Err(format!("Metal target does not support op {:?}", step.op)),
        }
    }
    Ok(())
}

pub(super) fn exec_flat(
    rt: &apple_gpu::Runtime,
    arena: &MetalArena,
    persistent: &Buffer,
    kernels: &[CompiledKernel],
    steps: &[FlatStep],
) -> Result<(), String> {
    if steps.is_empty() {
        return Ok(());
    }
    let abuf: &BufferRef = arena.buffer();
    let pbuf: &BufferRef = persistent.as_ref();
    metal::objc::rc::autoreleasepool(|| {
        let cmd = rt.queue.new_command_buffer();
        cmd.set_label("baux.step");
        let enc = apple_gpu::concurrent_encoder(cmd);
        enc.set_label("baux.step");
        let mut last_spec = usize::MAX;
        for (idx, st) in steps.iter().enumerate() {
            if idx > 0 && st.barrier {
                apple_gpu::barrier_buffers(enc);
            }
            if st.spec_idx != last_spec {
                enc.set_compute_pipeline_state(&kernels[st.spec_idx].pipe);
                last_spec = st.spec_idx;
            }
            for (slot, &loc) in st.bufs.iter().enumerate() {
                let (buf, off) = match loc {
                    BufLoc::Arena(o) => (abuf, o),
                    BufLoc::Persistent(o) => (pbuf, o),
                };
                enc.set_buffer(slot as u64, Some(buf), off);
            }
            enc.set_bytes(
                st.bufs.len() as u64,
                (st.words.len() * 4) as u64,
                st.words.as_ptr().cast(),
            );
            enc.dispatch_thread_groups(
                MTLSize {
                    width: u64::from(st.grid.groups[0]),
                    height: u64::from(st.grid.groups[1]),
                    depth: u64::from(st.grid.groups[2]),
                },
                MTLSize {
                    width: u64::from(st.grid.threads),
                    height: 1,
                    depth: 1,
                },
            );
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        if cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(format!("Metal flat status {:?}", cmd.status()));
        }
        Ok(())
    })
}
