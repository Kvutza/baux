//! Encodable optimizer updates. Submission and gradient production belong to
//! the training loop. All scratch and optimizer state remain on the device.
extern crate metal as metal_crate;

mod adam;
mod ir;
mod meq;
mod polar;

pub use adam::Adam;
pub use meq::{MeqMatrix, MeqVector};
pub use polar::{Muon, MuonVs};

use super::{Shape, Step};
use baux::apple_gpu::{PipeSpec, Runtime};
use baux::autotune::metal::compile_audited;
use baux::semantics::muon::exec::Extents;
use ir::IrKernels;
use metal_crate::foreign_types::{ForeignType, ForeignTypeRef};
use metal_crate::{
    Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef, ComputePipelineState,
    MTLCommandBufferStatus, MTLSize,
};
use std::sync::{Arc, OnceLock};

const SOURCE: &str = include_str!("update.metal");

pub(super) struct Kernels {
    pub(super) ir: IrKernels,
    pub(super) norm_tall: ComputePipelineState,
    pub(super) meq_col_rms: ComputePipelineState,
    pub(super) upd_tall: ComputePipelineState,
    pub(super) vs_upd_tall: ComputePipelineState,
    pub(super) meq_aux_col_rms: ComputePipelineState,
}

static KERNELS: OnceLock<Result<Arc<Kernels>, String>> = OnceLock::new();

impl Kernels {
    fn shared(runtime: &Runtime) -> Result<Arc<Self>, String> {
        KERNELS
            .get_or_init(|| Self::build(runtime).map(Arc::new))
            .as_ref()
            .map(Arc::clone)
            .map_err(Clone::clone)
    }

    fn build(runtime: &Runtime) -> Result<Self, String> {
        let ir = IrKernels::build(runtime)?;
        let compile = |name: &str,
                       max_threads: u64,
                       immutable_mask: u32|
         -> Result<ComputePipelineState, String> {
            let spec = PipeSpec {
                simd_multiple: true,
                max_threads,
                immutable_mask,
            };
            let (pipe, stats) = compile_audited(runtime, SOURCE, &[], "Muon/AdamW", name, spec)
                .map_err(|e| format!("kernel {name} compile failed: {e:?}"))?;
            if stats.spill_bytes != 0 || stats.fp_atomics != 0 {
                return Err(format!(
                    "kernel {name} failed audit: spill_bytes={}, fp_atomics={}",
                    stats.spill_bytes, stats.fp_atomics
                ));
            }
            Ok(pipe)
        };
        let result = Self {
            ir,
            norm_tall: compile("muon_norm_tall", 256, (1 << 0) | (1 << 1) | (1 << 3))?,
            meq_col_rms: compile("meq_col_rms", 256, (1 << 0) | (1 << 2))?,
            upd_tall: compile("muon_upd_tall", 256, (1 << 0) | (1 << 3) | (1 << 4))?,
            vs_upd_tall: compile(
                "muon_vs_upd_tall",
                256,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7),
            )?,
            meq_aux_col_rms: compile("meq_aux_col_rms", 256, (1 << 0) | (1 << 3) | (1 << 4))?,
        };
        if result
            .ir
            .momentum
            .pipe()
            .max_total_threads_per_threadgroup()
            < 256
            || result.ir.momentum.pipe().thread_execution_width() != 32
        {
            return Err("Muon norm reduction requires 256 threads and 32-lane SIMD groups".into());
        }
        Ok(result)
    }
}

fn extent(runtime: &Runtime, buffer: &BufferRef, offset: u64, bytes: u64) -> Result<(), String> {
    if offset % 4 != 0
        || offset
            .checked_add(bytes)
            .is_none_or(|n| n > buffer.length())
        || buffer.device().as_ptr() != runtime.device.as_ptr()
    {
        return Err("optimizer buffer extent, alignment, or device mismatch".into());
    }
    Ok(())
}

pub(super) fn bytes<T: Copy>(encoder: &ComputeCommandEncoderRef, slot: u64, value: &T) {
    encoder.set_bytes(slot, size_of::<T>() as u64, (value as *const T).cast());
}

pub(super) fn size3(width: u64, height: u64, depth: u64) -> MTLSize {
    MTLSize {
        width,
        height,
        depth,
    }
}

pub(super) fn elem_groups(count: u32) -> u64 {
    u64::from(count.div_ceil(256))
}

pub(super) fn run_encoder(
    command: &CommandBufferRef,
    body: impl FnOnce(&ComputeCommandEncoderRef) -> Result<(), String>,
) -> Result<(), String> {
    if command.status() != MTLCommandBufferStatus::NotEnqueued {
        return Err("optimizer requires an unsubmitted command buffer".into());
    }
    let encoder = command.new_compute_command_encoder();
    let result = body(encoder);
    encoder.end_encoding();
    result
}

pub(super) fn chunk_cap(matrix: Shape, workspace: &Workspace) -> u32 {
    let wide = matrix.wide();
    let per_mat = (u64::from(wide.rows) * u64::from(wide.cols)
        + u64::from(wide.rows) * u64::from(wide.rows))
        * 4;
    let budget = u64::from(workspace.chunk_mb.max(4)) * 1024 * 1024;
    let cap = if per_mat > 0 {
        (budget / per_mat).clamp(2, 65535) as u32
    } else {
        workspace.capacity.batch
    };
    workspace.capacity.batch.min(cap)
}

pub(super) trait PassUpdate {
    fn encode_pass(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String>;
}

pub(super) fn encode_cmd<T: PassUpdate>(
    opt: &mut T,
    command: &CommandBufferRef,
    weights: &BufferRef,
    offset: u64,
    gradient: &BufferRef,
    grad_offset: u64,
    step: Step,
) -> Result<(), String> {
    run_encoder(command, |enc| {
        opt.encode_pass(enc, weights, offset, gradient, grad_offset, step)
    })
}

pub(super) struct State {
    pub(super) runtime: Arc<Runtime>,
    pub(super) kernels: Arc<Kernels>,
    pub(super) master: Buffer,
    pub(super) momentum: Buffer,
    pub(super) count: u32,
    weights: Buffer,
    offset: u64,
}

impl State {
    pub(super) fn new(weights: &BufferRef, offset: u64, count: u32) -> Result<Self, String> {
        let runtime = Runtime::shared()?;
        if count == 0 || u64::from(count) * 4 > runtime.device.max_buffer_length() {
            return Err("optimizer state exceeds the device buffer limit".into());
        }
        extent(&runtime, weights, offset, u64::from(count) * 2)?;
        let kernels = Kernels::shared(&runtime)?;
        let master = runtime.private_buf::<f32>(count as usize);
        let momentum = runtime.private_buf::<f32>(count as usize);
        let command = runtime.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        let dispatched = kernels.ir.init.dispatch(
            encoder,
            &[("count", count)],
            &[],
            &[(weights, offset), (&master, 0), (&momentum, 0)],
        );
        encoder.end_encoding();
        dispatched?;
        command.commit();
        command.wait_until_completed();
        if command.status() != MTLCommandBufferStatus::Completed {
            return Err("optimizer state initialization failed".into());
        }
        Ok(Self {
            runtime,
            kernels,
            master,
            momentum,
            count,
            weights: weights.to_owned(),
            offset,
        })
    }

    pub(super) fn new_adam(
        weights: &BufferRef,
        offset: u64,
        count: u32,
    ) -> Result<(Self, Buffer), String> {
        let runtime = Runtime::shared()?;
        if count == 0 || u64::from(count) * 4 > runtime.device.max_buffer_length() {
            return Err("optimizer state exceeds the device buffer limit".into());
        }
        extent(&runtime, weights, offset, u64::from(count) * 2)?;
        let kernels = Kernels::shared(&runtime)?;
        let master = runtime.private_buf::<f32>(count as usize);
        let momentum = runtime.private_buf::<f32>(count as usize);
        let second = runtime.private_buf::<f32>(count as usize);
        let command = runtime.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        let dispatched = kernels.ir.adam_init.dispatch(
            encoder,
            &[("count", count)],
            &[],
            &[
                (weights, offset),
                (&master, 0),
                (&momentum, 0),
                (&second, 0),
            ],
        );
        encoder.end_encoding();
        dispatched?;
        command.commit();
        command.wait_until_completed();
        if command.status() != MTLCommandBufferStatus::Completed {
            return Err("AdamW state initialization failed".into());
        }
        Ok((
            Self {
                runtime,
                kernels,
                master,
                momentum,
                count,
                weights: weights.to_owned(),
                offset,
            },
            second,
        ))
    }

    pub(super) fn validate_buffers(
        &self,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        step.validate()?;
        extent(&self.runtime, weights, offset, u64::from(self.count) * 2)?;
        extent(
            &self.runtime,
            gradient,
            grad_offset,
            u64::from(self.count) * 4,
        )?;
        if weights.as_ptr() != self.weights.as_ptr()
            || offset != self.offset
            || weights.as_ptr() == gradient.as_ptr()
        {
            return Err("optimizer requires separate gradients and matching weight binding".into());
        }
        Ok(())
    }

    pub(super) fn validate(
        &self,
        command: &CommandBufferRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        self.validate_buffers(weights, offset, gradient, grad_offset, step)?;
        if command.status() != MTLCommandBufferStatus::NotEnqueued {
            return Err("optimizer requires an unsubmitted command buffer".into());
        }
        Ok(())
    }
}

/// One reusable scratch allocation for sequentially updated matrix banks.
/// Choose capacity from the largest bank, not from the total model parameters.
pub struct Workspace {
    pub(super) capacity: Shape,
    pub(super) chunk_mb: u32,
    pub(super) x: [Buffer; 2],
    pub(super) gram: Buffer,
    pub(super) polynomial: Buffer,
    pub(super) norms: Buffer,
    pub(super) row_rms: Buffer,
    pub(super) col_rms: Buffer,
    pub(super) axis_flags: Buffer,
    pub(super) decide: Buffer,
}

impl Workspace {
    pub fn new(capacity: Shape) -> Result<Self, String> {
        let capacity = Shape::new(capacity.rows, capacity.cols, capacity.batch)?;
        let runtime = Runtime::shared()?;
        let wide = capacity.wide();
        let gram = wide.rows as usize * wide.rows as usize * wide.batch as usize;
        if capacity.elements().max(gram) as u64 * 2 > runtime.device.max_buffer_length() {
            return Err("Muon workspace exceeds device buffer limit".into());
        }
        Ok(Self {
            capacity,
            chunk_mb: 64,
            x: [
                runtime.private_buf::<u16>(capacity.elements()),
                runtime.private_buf::<u16>(capacity.elements()),
            ],
            gram: runtime.private_buf::<u16>(gram),
            polynomial: runtime.private_buf::<u16>(gram),
            norms: runtime.private_buf::<f32>(capacity.batch as usize),
            row_rms: runtime.private_buf::<f32>(capacity.row_rms()),
            col_rms: runtime.private_buf::<f32>(capacity.col_rms()),
            axis_flags: runtime.private_buf::<u32>(capacity.batch as usize),
            decide: runtime.private_buf::<f32>(capacity.batch as usize * 4),
        })
    }

    pub fn chunk_mb(mut self, chunk_mb: u32) -> Self {
        self.chunk_mb = chunk_mb.max(4);
        self
    }

    pub(super) fn validate(&self, shape: Shape) -> Result<(), String> {
        let have = Extents {
            gram: (self.gram.length() / 2) as usize,
            row_rms: (self.row_rms.length() / 4) as usize,
            col_rms: (self.col_rms.length() / 4) as usize,
            ..Extents::need(self.capacity)
        };
        if !Extents::need(shape).fits(have) {
            return Err("Muon bank exceeds workspace capacity".into());
        }
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        [
            &self.x[0],
            &self.x[1],
            &self.gram,
            &self.polynomial,
            &self.norms,
            &self.row_rms,
            &self.col_rms,
            &self.axis_flags,
            &self.decide,
        ]
        .iter()
        .map(|b| b.length())
        .sum()
    }
}
