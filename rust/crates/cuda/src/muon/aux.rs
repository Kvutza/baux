use crate::{CudaResult, cuda_error};
use baux_cuda_device::muon::{Shape, Step, updates};
use cuda_core::{CudaStream, DeviceBuffer};

use super::polar::{blocks_cfg, run, vec_cfg};

/// MeqMuon two-sided normalized momentum for non-hidden 2D matrices `[rows,
/// cols]` (e.g. `[WIDTH, VOCAB]` readout).
pub struct MeqMatrix {
    kernels: updates::LoadedModule,
    shape: Shape,
    master: DeviceBuffer<f32>,
    momentum: DeviceBuffer<f32>,
    col_inv: DeviceBuffer<f32>,
    row_inv: DeviceBuffer<f32>,
    weights: u64,
}

impl MeqMatrix {
    pub fn new(
        stream: &CudaStream,
        rows: u32,
        cols: u32,
        weights: &DeviceBuffer<u16>,
    ) -> CudaResult<Self> {
        let shape = Shape::new(rows, cols, 1)?;
        let count = shape.elements();
        if weights.len() != count || !std::sync::Arc::ptr_eq(weights.context(), stream.context()) {
            return Err("MeqMatrix weight extent or context mismatch".into());
        }
        // SAFETY: generated bindings load their own embedded device module.
        let kernels = unsafe { updates::load(stream.context()) }.map_err(cuda_error)?;
        let mut master = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let mut momentum = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let col_inv = DeviceBuffer::zeroed(stream, cols as usize).map_err(cuda_error)?;
        let row_inv = DeviceBuffer::zeroed(stream, rows as usize).map_err(cuda_error)?;
        run!(
            kernels,
            prepare_init,
            init,
            vec_cfg(count),
            stream,
            weights,
            &mut master,
            &mut momentum,
            count as u32
        )?;
        Ok(Self {
            kernels,
            shape,
            master,
            momentum,
            col_inv,
            row_inv,
            weights: weights.cu_deviceptr(),
        })
    }

    pub fn step(
        &mut self,
        stream: &CudaStream,
        weights: &mut DeviceBuffer<u16>,
        gradient: &DeviceBuffer<f32>,
        step: Step,
    ) -> CudaResult<()> {
        let step = step.equilibrated();
        step.validate()?;
        let count = self.shape.elements();
        if weights.cu_deviceptr() != self.weights
            || weights.len() != count
            || gradient.len() != count
            || !std::sync::Arc::ptr_eq(self.master.context(), stream.context())
            || !std::sync::Arc::ptr_eq(gradient.context(), stream.context())
        {
            return Err("MeqMatrix binding, gradient extent, or context mismatch".into());
        }
        run!(
            self.kernels,
            prepare_meq_aux_col_rms,
            meq_aux_col_rms,
            blocks_cfg(self.shape.cols.div_ceil(256), 256),
            stream,
            gradient,
            &mut self.momentum,
            &mut self.col_inv,
            self.shape,
            step
        )?;
        run!(
            self.kernels,
            prepare_meq_aux_row_rms,
            meq_aux_row_rms,
            blocks_cfg(self.shape.rows, 256),
            stream,
            &self.momentum,
            &self.col_inv,
            &mut self.row_inv,
            self.shape
        )?;
        run!(
            self.kernels,
            prepare_meq_aux_apply,
            meq_aux_apply,
            blocks_cfg((count as u32).div_ceil(256), 256),
            stream,
            &self.momentum,
            &self.col_inv,
            &self.row_inv,
            &mut self.master,
            weights,
            self.shape,
            step
        )
    }
}

/// MeqMuon global-RMS normalized momentum for 1D parameter vectors.
pub struct MeqVector {
    kernels: updates::LoadedModule,
    master: DeviceBuffer<f32>,
    momentum: DeviceBuffer<f32>,
    partials: DeviceBuffer<f32>,
    norm: DeviceBuffer<f32>,
    weights: u64,
}

impl MeqVector {
    pub fn new(stream: &CudaStream, weights: &DeviceBuffer<u16>) -> CudaResult<Self> {
        let count = weights.len();
        if count == 0
            || count > u32::MAX as usize
            || !std::sync::Arc::ptr_eq(weights.context(), stream.context())
        {
            return Err("MeqVector weight extent or context mismatch".into());
        }
        // SAFETY: generated bindings load their own embedded device module.
        let kernels = unsafe { updates::load(stream.context()) }.map_err(cuda_error)?;
        let mut master = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let mut momentum = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let chunks = (count as u32).div_ceil(8192) as usize;
        let partials = DeviceBuffer::zeroed(stream, chunks).map_err(cuda_error)?;
        let norm = DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?;
        run!(
            kernels,
            prepare_init,
            init,
            vec_cfg(count),
            stream,
            weights,
            &mut master,
            &mut momentum,
            count as u32
        )?;
        Ok(Self {
            kernels,
            master,
            momentum,
            partials,
            norm,
            weights: weights.cu_deviceptr(),
        })
    }

    pub fn step(
        &mut self,
        stream: &CudaStream,
        weights: &mut DeviceBuffer<u16>,
        gradient: &DeviceBuffer<f32>,
        step: Step,
    ) -> CudaResult<()> {
        let step = step.equilibrated();
        step.validate()?;
        let count = self.master.len();
        if weights.cu_deviceptr() != self.weights
            || weights.len() != count
            || gradient.len() != count
            || !std::sync::Arc::ptr_eq(self.master.context(), stream.context())
            || !std::sync::Arc::ptr_eq(gradient.context(), stream.context())
        {
            return Err("MeqVector binding, gradient extent, or context mismatch".into());
        }
        let n = count as u32;
        run!(
            self.kernels,
            prepare_meq_vec_mom,
            meq_vec_mom,
            blocks_cfg(n.div_ceil(8192), 256),
            stream,
            gradient,
            &mut self.momentum,
            &mut self.partials,
            n,
            step
        )?;
        run!(
            self.kernels,
            prepare_meq_vec_norm,
            meq_vec_norm,
            blocks_cfg(1, 256),
            stream,
            &self.partials,
            &mut self.norm,
            n
        )?;
        run!(
            self.kernels,
            prepare_meq_vec_apply,
            meq_vec_apply,
            blocks_cfg(n.div_ceil(256), 256),
            stream,
            &self.momentum,
            &self.norm,
            &mut self.master,
            weights,
            n,
            step
        )
    }
}

pub struct Adam {
    kernels: updates::LoadedModule,
    master: DeviceBuffer<f32>,
    first: DeviceBuffer<f32>,
    second: DeviceBuffer<f32>,
    weights: u64,
    updates: u32,
}

impl Adam {
    pub fn new(stream: &CudaStream, weights: &DeviceBuffer<u16>) -> CudaResult<Self> {
        let count = weights.len();
        if count == 0
            || count > u32::MAX as usize
            || !std::sync::Arc::ptr_eq(weights.context(), stream.context())
        {
            return Err("AdamW weight extent or context mismatch".into());
        }
        // SAFETY: generated bindings load their own embedded device module.
        let kernels = unsafe { updates::load(stream.context()) }.map_err(cuda_error)?;
        let mut master = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let mut first = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        let mut second = DeviceBuffer::zeroed(stream, count).map_err(cuda_error)?;
        run!(
            kernels,
            prepare_adam_init,
            adam_init,
            vec_cfg(count),
            stream,
            weights,
            &mut master,
            &mut first,
            &mut second,
            count as u32
        )?;
        Ok(Self {
            kernels,
            master,
            first,
            second,
            weights: weights.cu_deviceptr(),
            updates: 0,
        })
    }

    pub fn step(
        &mut self,
        stream: &CudaStream,
        weights: &mut DeviceBuffer<u16>,
        gradient: &DeviceBuffer<f32>,
        step: Step,
    ) -> CudaResult<()> {
        let updates = self
            .updates
            .checked_add(1)
            .ok_or("AdamW update count overflow")?;
        let step = step.adam(updates)?;
        let count = self.master.len();
        if weights.cu_deviceptr() != self.weights
            || weights.len() != count
            || gradient.len() != count
            || !std::sync::Arc::ptr_eq(self.master.context(), stream.context())
            || !std::sync::Arc::ptr_eq(gradient.context(), stream.context())
        {
            return Err("AdamW binding, gradient extent, or context mismatch".into());
        }
        run!(
            self.kernels,
            prepare_adam,
            adam,
            vec_cfg(count),
            stream,
            gradient,
            &mut self.first,
            &mut self.second,
            &mut self.master,
            weights,
            count as u32,
            step
        )?;
        self.updates = updates;
        Ok(())
    }
}
