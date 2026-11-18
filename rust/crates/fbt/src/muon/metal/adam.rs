//! Metal 4 decoupled `AdamW` optimizer for embeddings, readout, norms, and
//! biases.

use super::metal_crate::{Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef};
use super::{State, Step};

/// Embeddings/readout, normalization gains, biases, and scalar controls use
/// AdamW. Their layout is not treated as a projection matrix by Muon.
pub struct Adam {
    state: State,
    second: Buffer,
    updates: u32,
}

impl Adam {
    pub fn new(weights: &BufferRef, offset: u64, count: u32) -> Result<Self, String> {
        let (state, second) = State::new_adam(weights, offset, count)?;
        Ok(Self {
            state,
            second,
            updates: 0,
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
        let next = self
            .updates
            .checked_add(1)
            .ok_or("AdamW update count overflow")?;
        let step = step.adam(next)?;
        self.state
            .validate(command, weights, offset, gradient, grad_offset, step)?;
        let encoder = command.new_compute_command_encoder();
        let dispatched = self.dispatch_adam(encoder, weights, offset, gradient, grad_offset, step);
        encoder.end_encoding();
        dispatched?;
        self.updates = next;
        Ok(())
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
        let next = self
            .updates
            .checked_add(1)
            .ok_or("AdamW update count overflow")?;
        let step = step.adam(next)?;
        self.state
            .validate_buffers(weights, offset, gradient, grad_offset, step)?;
        self.dispatch_adam(encoder, weights, offset, gradient, grad_offset, step)?;
        self.updates = next;
        Ok(())
    }

    fn dispatch_adam(
        &self,
        encoder: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        let scalars = [
            step.scale,
            step.momentum,
            1.0 - step.momentum,
            step.beta2,
            1.0 - step.beta2,
            1.0 / step.bias2.sqrt(),
            step.epsilon,
            -step.rate / step.bias1,
            (-step.rate).mul_add(step.decay, 1.0),
        ];
        self.state.kernels.ir.adam.dispatch(
            encoder,
            &[("count", self.state.count)],
            &scalars,
            &[
                (gradient, grad_offset),
                (&self.state.momentum, 0),
                (&self.second, 0),
                (&self.state.master, 0),
                (weights, offset),
            ],
        )
    }
}
