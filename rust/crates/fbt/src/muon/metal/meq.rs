//! MeqMuon auxiliary 2D matrix and 1D vector Metal 4 optimizers.

use super::metal_crate::{Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef};
use super::{PassUpdate, Shape, State, Step, encode_cmd};
use baux::apple_gpu::barrier_buffers;

/// MeqMuon two-sided normalized momentum for non-hidden 2D matrices (e.g.
/// `[WIDTH, VOCAB]` readout/embedding table), eliminating AdamW's second-moment
/// buffer.
pub struct MeqMatrix {
    state: State,
    shape: Shape,
    col_inv: Buffer,
    row_inv: Buffer,
}

impl MeqMatrix {
    pub fn new(rows: u32, cols: u32, weights: &BufferRef, offset: u64) -> Result<Self, String> {
        let shape = Shape::new(rows, cols, 1)?;
        let state = State::new(weights, offset, shape.elements() as u32)?;
        let col_inv = state.runtime.buffer::<f32>(cols as usize);
        let row_inv = state.runtime.buffer::<f32>(rows as usize);
        Ok(Self {
            state,
            shape,
            col_inv,
            row_inv,
        })
    }

    pub fn encode(
        &mut self,
        command: &CommandBufferRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        self.state.validate(
            command,
            weights,
            offset,
            gradient,
            grad_offset,
            step.equilibrated(),
        )?;
        encode_cmd(self, command, weights, offset, gradient, grad_offset, step)
    }

    pub(crate) fn encode_pass(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        let step = step.equilibrated();
        self.state
            .validate_buffers(weights, offset, gradient, grad_offset, step)?;
        let k = &self.state.kernels;

        let count = self.shape.elements() as u32;
        k.ir.aux_mom.dispatch(
            encoder,
            &[("count", count)],
            &[step.momentum],
            &[(gradient, grad_offset), (&self.state.momentum, 0)],
        )?;
        barrier_buffers(encoder);
        k.ir.aux_sum.dispatch(
            encoder,
            &[("rows", self.shape.rows), ("cols", self.shape.cols)],
            &[],
            &[(&self.state.momentum, 0), (&self.col_inv, 0)],
        )?;
        barrier_buffers(encoder);
        k.ir.aux_inv.dispatch(
            encoder,
            &[("cols", self.shape.cols)],
            &[
                1.0 / self.shape.rows as f32,
                baux::semantics::muon::MEQ_FLOOR,
            ],
            &[(&self.col_inv, 0)],
        )?;
        barrier_buffers(encoder);

        k.ir.meq_aux_row_rms.dispatch(
            encoder,
            &[("rows", self.shape.rows), ("cols", self.shape.cols)],
            &[
                1.0 / self.shape.cols as f32,
                baux::semantics::muon::MEQ_FLOOR,
            ],
            &[
                (&self.state.momentum, 0),
                (&self.col_inv, 0),
                (&self.row_inv, 0),
            ],
        )?;
        barrier_buffers(encoder);

        let step_scale = -step.rate * step.scale;
        let decay = (-step.rate).mul_add(step.decay, 1.0);
        k.ir.meq_aux_apply.dispatch(
            encoder,
            &[("rows", self.shape.rows), ("cols", self.shape.cols)],
            &[step_scale, decay],
            &[
                (&self.state.momentum, 0),
                (&self.col_inv, 0),
                (&self.row_inv, 0),
                (&self.state.master, 0),
                (weights, offset),
            ],
        )
    }

    pub fn state_bytes(&self) -> u64 {
        self.state.master.length()
            + self.state.momentum.length()
            + self.col_inv.length()
            + self.row_inv.length()
    }
}

impl PassUpdate for MeqMatrix {
    fn encode_pass(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        MeqMatrix::encode_pass(self, encoder, weights, offset, gradient, grad_offset, step)
    }
}

/// MeqMuon global-RMS normalized momentum for 1D parameter vectors (RMSNorm
/// gains, biases, scalar controls), eliminating AdamW's second-moment buffer.
pub struct MeqVector {
    state: State,
    norm: Buffer,
}

impl MeqVector {
    pub fn new(weights: &BufferRef, offset: u64, count: u32) -> Result<Self, String> {
        let state = State::new(weights, offset, count)?;
        let norm = state.runtime.buffer::<f32>(1);
        Ok(Self { state, norm })
    }

    pub fn encode(
        &mut self,
        command: &CommandBufferRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        encode_cmd(self, command, weights, offset, gradient, grad_offset, step)
    }

    pub(crate) fn encode_pass(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        let step = step.equilibrated();
        self.state
            .validate_buffers(weights, offset, gradient, grad_offset, step)?;
        let scalars = [
            step.momentum,
            1.0 / self.state.count as f32,
            -step.rate * step.scale,
            (-step.rate).mul_add(step.decay, 1.0),
            baux::semantics::muon::MEQ_FLOOR,
        ];
        self.state.kernels.ir.meq_vec_step.dispatch(
            encoder,
            &[("count", self.state.count)],
            &scalars,
            &[
                (gradient, grad_offset),
                (&self.state.momentum, 0),
                (&self.norm, 0),
                (&self.state.master, 0),
                (weights, offset),
            ],
        )
    }

    pub fn state_bytes(&self) -> u64 {
        self.state.master.length() + self.state.momentum.length() + self.norm.length()
    }
}

impl PassUpdate for MeqVector {
    fn encode_pass(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        MeqVector::encode_pass(self, encoder, weights, offset, gradient, grad_offset, step)
    }
}
