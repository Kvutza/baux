//! Metal 4 `Muon` and `MuonVs` Polar Express matrix optimizers.

use super::metal_crate::{Buffer, BufferRef, CommandBufferRef, ComputeCommandEncoderRef};
use super::{Kernels, Shape, State, Step, Workspace, chunk_cap, run_encoder};
use baux::apple_gpu::barrier_buffers;
use baux::semantics::muon::{Polynomial, exec};

/// One chunk of a matrix bank encoded through the shared `exec` control flow.
struct Pass<'a> {
    k: &'a Kernels,
    ws: &'a Workspace,
    enc: &'a ComputeCommandEncoderRef,
    weights: &'a BufferRef,
    weight_offset: u64,
    gradient: &'a BufferRef,
    gradient_offset: u64,
    state_offset: u64,
    master: &'a Buffer,
    momentum: &'a Buffer,
    variance: Option<&'a Buffer>,
    shape: Shape,
    step: Step,
}

impl Pass<'_> {
    fn tall(&self) -> bool {
        self.shape.rows > self.shape.cols
    }
}

impl exec::MuonExec for Pass<'_> {
    type Err = String;

    fn momentum(self) -> Result<Self, String> {
        let count = self.shape.elements() as u32;
        let beta = self.step.momentum;
        let one_m = 1.0 - beta;
        if let Some(variance) = self.variance {
            let scalars = [
                beta,
                one_m,
                beta * one_m,
                1.0 / self.step.bias1,
                beta / one_m,
                self.step.epsilon,
            ];
            self.k.ir.vs_momentum.dispatch(
                self.enc,
                &[("count", count)],
                &scalars,
                &[
                    (self.gradient, self.gradient_offset),
                    (self.momentum, self.state_offset),
                    (variance, self.state_offset),
                ],
            )?;
        } else {
            self.k.ir.momentum.dispatch(
                self.enc,
                &[("count", count)],
                &[beta, one_m],
                &[
                    (self.gradient, self.gradient_offset),
                    (self.momentum, self.state_offset),
                ],
            )?;
        }
        Ok(self)
    }

    fn norm(self) -> Result<Self, String> {
        let (e, k, ws, shape) = (self.enc, self.k, self.ws, self.shape);
        let size = shape.rows * shape.cols;
        if !self.tall() {
            k.ir.norm_wide.dispatch(
                e,
                &[("batch", shape.batch), ("size", size)],
                &[self.step.epsilon],
                &[
                    (self.gradient, self.gradient_offset),
                    (&ws.norms, 0),
                    (&ws.x[0], 0),
                ],
            )?;
            return Ok(self);
        }
        k.ir.norm_sum.dispatch(
            e,
            &[("batch", shape.batch), ("size", size)],
            &[],
            &[(self.gradient, self.gradient_offset), (&ws.norms, 0)],
        )?;
        barrier_buffers(e);
        k.ir.norm_scale.dispatch(
            e,
            &[("batch", shape.batch)],
            &[self.step.epsilon],
            &[(&ws.norms, 0)],
        )?;
        barrier_buffers(e);

        k.ir.scale_f16.dispatch(
            e,
            &[("batch", shape.batch), ("size", size)],
            &[],
            &[
                (self.gradient, self.gradient_offset),
                (&ws.norms, 0),
                (&ws.x[1], 0),
            ],
        )?;
        barrier_buffers(e);
        let stride = u64::from(size) * 2;
        for b in 0..u64::from(shape.batch) {
            k.ir.f16_trans.dispatch(
                e,
                &[("m", shape.rows), ("n", shape.cols)],
                &[],
                &[(&ws.x[1], b * stride), (&ws.x[0], b * stride)],
            )?;
        }
        Ok(self)
    }

    fn gram(self, from: usize) -> Result<Self, String> {
        let (e, k, ws) = (self.enc, self.k, self.ws);
        let wide = self.shape.wide();
        let kernel = if wide.rows <= 64 {
            &k.ir.gram32
        } else {
            &k.ir.gram64
        };
        kernel.dispatch(
            e,
            &[("batch", wide.batch), ("m", wide.rows), ("n", wide.cols)],
            &[],
            &[(&ws.x[from], 0), (&ws.gram, 0)],
        )?;
        Ok(self)
    }

    fn poly(self, p: &Polynomial) -> Result<Self, String> {
        let (e, k, ws) = (self.enc, self.k, self.ws);
        let wide = self.shape.wide();
        let count = wide.batch * wide.rows * wide.rows;
        k.ir.polar_scale.dispatch(
            e,
            &[("count", count)],
            &[p.b],
            &[(&ws.gram, 0), (&ws.polynomial, 0)],
        )?;
        barrier_buffers(e);
        let kernel = if wide.rows <= 64 {
            &k.ir.poly32
        } else {
            &k.ir.poly64
        };
        kernel.dispatch(
            e,
            &[("batch", wide.batch), ("m", wide.rows)],
            &[p.c],
            &[(&ws.gram, 0), (&ws.polynomial, 0)],
        )?;
        Ok(self)
    }

    fn stepx(self, from: usize, p: &Polynomial) -> Result<Self, String> {
        let (e, k, ws) = (self.enc, self.k, self.ws);
        let wide = self.shape.wide();
        let count = wide.elements() as u32;
        k.ir.polar_scale.dispatch(
            e,
            &[("count", count)],
            &[p.a],
            &[(&ws.x[from], 0), (&ws.x[1 - from], 0)],
        )?;
        barrier_buffers(e);
        let kernel = if wide.rows <= 64 {
            &k.ir.step32
        } else {
            &k.ir.step64
        };
        kernel.dispatch(
            e,
            &[("batch", wide.batch), ("m", wide.rows), ("n", wide.cols)],
            &[],
            &[(&ws.polynomial, 0), (&ws.x[from], 0), (&ws.x[1 - from], 0)],
        )?;
        Ok(self)
    }

    fn row_rms(self, dir: usize) -> Result<Self, String> {
        let (e, k, ws) = (self.enc, self.k, self.ws);
        let wide = self.shape.wide();
        let rows = wide.batch * wide.rows;
        k.ir.meq_row_sum.dispatch(
            e,
            &[("rows", rows), ("cols", wide.cols)],
            &[],
            &[(&ws.x[dir], 0), (&ws.row_rms, 0)],
        )?;
        barrier_buffers(e);
        k.ir.meq_rms_sqrt.dispatch(
            e,
            &[("count", rows)],
            &[1.0 / wide.cols as f32],
            &[(&ws.row_rms, 0)],
        )?;
        Ok(self)
    }

    fn col_rms(self, dir: usize) -> Result<Self, String> {
        let (e, k, ws) = (self.enc, self.k, self.ws);
        let wide = self.shape.wide();
        let cols = wide.batch * wide.cols;
        k.ir.col_sum.dispatch(
            e,
            &[
                ("batch", wide.batch),
                ("rows", wide.rows),
                ("cols", wide.cols),
            ],
            &[],
            &[(&ws.x[dir], 0), (&ws.col_rms, 0)],
        )?;
        barrier_buffers(e);
        k.ir.meq_rms_sqrt.dispatch(
            e,
            &[("count", cols)],
            &[1.0 / wide.rows as f32],
            &[(&ws.col_rms, 0)],
        )?;
        Ok(self)
    }

    fn decide(self) -> Result<Self, String> {
        let (e, k, ws) = (self.enc, self.k, self.ws);
        let wide = self.shape.wide();
        let batch = self.shape.batch;
        let floor = baux::semantics::muon::MEQ_FLOOR;
        let slot = u64::from(ws.capacity.batch) * 4;
        let (s_sum, s_cnt, s_mean, s_cv_row) = (0, slot, slot * 2, slot * 3);

        k.ir.meq_gate.dispatch(
            e,
            &[("batch", batch), ("cols", wide.rows)],
            &[wide.cols as f32],
            &[(&ws.row_rms, 0), (&ws.norms, 0)],
        )?;
        k.ir.meq_active_sum.dispatch(
            e,
            &[("batch", batch), ("cols", wide.rows)],
            &[floor],
            &[(&ws.row_rms, 0), (&ws.decide, s_sum)],
        )?;
        barrier_buffers(e);

        k.ir.meq_active_cnt.dispatch(
            e,
            &[("batch", batch), ("cols", wide.rows)],
            &[floor],
            &[
                (&ws.row_rms, 0),
                (&ws.decide, s_sum),
                (&ws.decide, s_cnt),
                (&ws.decide, s_mean),
            ],
        )?;
        barrier_buffers(e);

        k.ir.meq_cv_scale.dispatch(
            e,
            &[("batch", batch), ("cols", wide.rows)],
            &[floor],
            &[
                (&ws.row_rms, 0),
                (&ws.decide, s_mean),
                (&ws.decide, s_cnt),
                (&ws.norms, 0),
                (&ws.decide, s_cv_row),
            ],
        )?;
        k.ir.meq_active_sum.dispatch(
            e,
            &[("batch", batch), ("cols", wide.cols)],
            &[floor],
            &[(&ws.col_rms, 0), (&ws.decide, s_sum)],
        )?;
        barrier_buffers(e);

        k.ir.meq_active_cnt.dispatch(
            e,
            &[("batch", batch), ("cols", wide.cols)],
            &[floor],
            &[
                (&ws.col_rms, 0),
                (&ws.decide, s_sum),
                (&ws.decide, s_cnt),
                (&ws.decide, s_mean),
            ],
        )?;
        barrier_buffers(e);

        k.ir.meq_cv_scale.dispatch(
            e,
            &[("batch", batch), ("cols", wide.cols)],
            &[floor],
            &[
                (&ws.col_rms, 0),
                (&ws.decide, s_mean),
                (&ws.decide, s_cnt),
                (&ws.norms, 0),
                (&ws.decide, s_sum),
            ],
        )?;
        barrier_buffers(e);

        let tall = if self.tall() { 1.0 } else { 0.0 };
        k.ir.meq_axis.dispatch(
            e,
            &[("batch", batch)],
            &[tall],
            &[
                (&ws.decide, s_cv_row),
                (&ws.decide, s_sum),
                (&ws.axis_flags, 0),
            ],
        )?;
        Ok(self)
    }

    fn update(self, dir: usize, equilibrated: bool) -> Result<Self, String> {
        let (e, k, ws, shape) = (self.enc, self.k, self.ws, self.shape);
        let tall = self.tall();
        if !tall {
            let decay = (-self.step.rate).mul_add(self.step.decay, 1.0);
            let step_scale = -self.step.rate * self.step.scale;
            if !equilibrated {
                k.ir.upd_wide.dispatch(
                    e,
                    &[("count", shape.elements() as u32)],
                    &[step_scale, decay],
                    &[
                        (&ws.x[dir], 0),
                        (self.master, self.state_offset),
                        (self.weights, self.weight_offset),
                    ],
                )?;
                return Ok(self);
            }
            let size = u64::from(shape.rows) * u64::from(shape.cols);
            for b in 0..u64::from(shape.batch) {
                k.ir.vs_upd_wide.dispatch(
                    e,
                    &[("rows", shape.rows), ("cols", shape.cols)],
                    &[step_scale, decay],
                    &[
                        (&ws.x[dir], b * size * 2),
                        (&ws.row_rms, b * u64::from(shape.rows) * 4),
                        (&ws.col_rms, b * u64::from(shape.cols) * 4),
                        (&ws.axis_flags, b * 4),
                        (self.master, self.state_offset + b * size * 4),
                        (self.weights, self.weight_offset + b * size * 2),
                    ],
                )?;
            }
            return Ok(self);
        }
        let size = u64::from(shape.rows) * u64::from(shape.cols);
        let stride = size * 2;
        for b in 0..u64::from(shape.batch) {
            k.ir.f16_trans.dispatch(
                e,
                &[("m", shape.cols), ("n", shape.rows)],
                &[],
                &[(&ws.x[dir], b * stride), (&ws.x[1 - dir], b * stride)],
            )?;
        }
        barrier_buffers(e);
        let decay = (-self.step.rate).mul_add(self.step.decay, 1.0);
        let step_scale = -self.step.rate * self.step.scale;
        if !equilibrated {
            k.ir.upd_wide.dispatch(
                e,
                &[("count", shape.elements() as u32)],
                &[step_scale, decay],
                &[
                    (&ws.x[1 - dir], 0),
                    (self.master, self.state_offset),
                    (self.weights, self.weight_offset),
                ],
            )?;
            return Ok(self);
        }
        for b in 0..u64::from(shape.batch) {
            k.ir.vs_tall.dispatch(
                e,
                &[("rows", shape.rows), ("cols", shape.cols)],
                &[step_scale, decay],
                &[
                    (&ws.x[1 - dir], b * stride),
                    (&ws.row_rms, b * u64::from(shape.cols) * 4),
                    (&ws.col_rms, b * u64::from(shape.rows) * 4),
                    (&ws.axis_flags, b * 4),
                    (self.master, self.state_offset + b * size * 4),
                    (self.weights, self.weight_offset + b * stride),
                ],
            )?;
        }
        Ok(self)
    }

    fn fence(self) -> Self {
        barrier_buffers(self.enc);
        self
    }
}

/// Encodes every batch chunk that fits the workspace through one `flow` pass.
#[allow(clippy::too_many_arguments)]
fn each_chunk(
    shape: Shape,
    workspace: &Workspace,
    encoder: &ComputeCommandEncoderRef,
    weight_offset: u64,
    gradient_offset: u64,
    mut flow: impl FnMut(Shape, u64, u64, u64) -> Result<(), String>,
) -> Result<(), String> {
    let matrix = Shape::new(shape.rows, shape.cols, 1)?;
    let weight_stride = matrix.elements() as u64 * 2;
    let gradient_stride = matrix.elements() as u64 * 4;
    let max_batch = chunk_cap(matrix, workspace);
    let mut batch = 0;
    while batch < shape.batch {
        let count = (shape.batch - batch).min(max_batch);
        let chunk = Shape::new(shape.rows, shape.cols, count)?;
        workspace.validate(chunk)?;
        if batch > 0 {
            barrier_buffers(encoder);
        }
        let at = u64::from(batch);
        flow(
            chunk,
            weight_offset + at * weight_stride,
            gradient_offset + at * gradient_stride,
            at * gradient_stride,
        )?;
        batch += count;
    }
    Ok(())
}

/// One matrix bank, with independent momentum and polar normalization for each
/// matrix. Experts are a batch; never flatten their expert axis into a matrix.
pub struct Muon {
    state: State,
    shape: Shape,
}

impl Muon {
    pub fn new(shape: Shape, weights: &BufferRef, offset: u64) -> Result<Self, String> {
        let shape = Shape::new(shape.rows, shape.cols, shape.batch)?;
        let state = State::new(weights, offset, shape.elements() as u32)?;
        Ok(Self { shape, state })
    }

    /// Consumes FP32 gradients in place and encodes all five polar iterations
    /// within a single compute command encoder using Metal 4 fused TensorOps.
    /// `scale` multiplies the RMS matching factor 0.2 * sqrt(max(rows, cols)).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        workspace: &mut Workspace,
        command: &CommandBufferRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        self.state
            .validate(command, weights, offset, gradient, grad_offset, step)?;
        run_encoder(command, |enc| {
            self.encode_pass(workspace, enc, weights, offset, gradient, grad_offset, step)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_pass(
        &mut self,
        workspace: &Workspace,
        encoder: &ComputeCommandEncoderRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        self.state
            .validate_buffers(weights, offset, gradient, grad_offset, step)?;
        let step = step.muon_scaled(self.shape);
        let state = &self.state;
        each_chunk(
            self.shape,
            workspace,
            encoder,
            offset,
            grad_offset,
            |shape, weight_offset, gradient_offset, state_offset| {
                exec::muon(Pass {
                    k: &state.kernels,
                    ws: workspace,
                    enc: encoder,
                    weights,
                    weight_offset,
                    gradient,
                    gradient_offset,
                    state_offset,
                    master: &state.master,
                    momentum: &state.momentum,
                    variance: None,
                    shape,
                    step,
                })
            },
        )
    }

    pub fn state_bytes(&self) -> u64 {
        self.state.master.length() + self.state.momentum.length()
    }
}

/// Variance-Adaptive Matrix-Equilibrated Muon (`Muon-VS`, arXiv:2601.14603 +
/// `MeqMuon` adaptive row/col equilibration, arXiv:2609.35701) for hidden 2D
/// projection matrices.
pub struct MuonVs {
    state: State,
    variance: Buffer,
    shape: Shape,
    updates: u32,
}

impl MuonVs {
    pub fn new(shape: Shape, weights: &BufferRef, offset: u64) -> Result<Self, String> {
        let shape = Shape::new(shape.rows, shape.cols, shape.batch)?;
        let (state, variance) = State::new_adam(weights, offset, shape.elements() as u32)?;
        Ok(Self {
            state,
            variance,
            shape,
            updates: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        workspace: &mut Workspace,
        command: &CommandBufferRef,
        weights: &BufferRef,
        offset: u64,
        gradient: &BufferRef,
        grad_offset: u64,
        step: Step,
    ) -> Result<(), String> {
        run_encoder(command, |enc| {
            self.encode_pass(workspace, enc, weights, offset, gradient, grad_offset, step)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_pass(
        &mut self,
        workspace: &Workspace,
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
            .ok_or("Muon-VS update count overflow")?;
        let step = step.variance_step(next)?.equilibrated();
        self.state
            .validate_buffers(weights, offset, gradient, grad_offset, step)?;
        let (state, variance) = (&self.state, &self.variance);
        each_chunk(
            self.shape,
            workspace,
            encoder,
            offset,
            grad_offset,
            |shape, weight_offset, gradient_offset, state_offset| {
                exec::muon_vs(Pass {
                    k: &state.kernels,
                    ws: workspace,
                    enc: encoder,
                    weights,
                    weight_offset,
                    gradient,
                    gradient_offset,
                    state_offset,
                    master: &state.master,
                    momentum: &state.momentum,
                    variance: Some(variance),
                    shape,
                    step,
                })
            },
        )?;
        self.updates = next;
        Ok(())
    }

    pub fn state_bytes(&self) -> u64 {
        self.state.master.length() + self.state.momentum.length() + self.variance.length()
    }
}
