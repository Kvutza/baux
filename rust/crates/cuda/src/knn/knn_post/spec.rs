use baux_cuda_device::BatchValue;
use cuda_core::{CudaStream, DeviceBuffer};

use crate::capture::{CudaResult, copy_prefix, cuda_error};
use crate::knn::next_capacity;

#[derive(Clone, Copy, Debug)]
pub struct PosteriorSpec {
    pub metrics: usize,
    pub input_k: usize,
    pub used_k: usize,
    pub skip: usize,
    pub epistemic_scale: f32,
    pub aleatoric_scale: f32,
    pub epsilon: f32,
}

#[derive(Debug)]
pub struct PosteriorOutput {
    pub means: Vec<f32>,
    pub errors: Vec<f32>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct WeightedSpec {
    pub metrics: usize,
    pub input_k: usize,
    pub used_k: usize,
    pub skip: usize,
    pub epistemic_scale: f32,
    pub aleatoric_scale: f32,
    pub epsilon: f32,
    pub observation_noise: bool,
}

#[derive(Debug)]
pub struct WeightedOutput {
    pub weights: Vec<f32>,
    pub l2: Vec<f32>,
    pub means: Vec<f32>,
    pub errors: Vec<f32>,
    pub epistemic: Vec<f32>,
    pub aleatoric: Vec<f32>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchSpec {
    pub metrics: usize,
    pub input_k: usize,
    pub epsilon: f32,
    pub observation_noise: bool,
}

#[derive(Debug)]
pub struct BatchOutput {
    pub means: Vec<f32>,
    pub errors: Vec<f32>,
    pub epistemic: Vec<f32>,
    pub aleatoric: Vec<f32>,
}

#[derive(Debug)]
pub struct DrawOutput {
    pub draws: Vec<f64>,
    pub indices: Vec<u32>,
}

pub(crate) struct PosteriorScratch {
    outcome_capacity: usize,
    variance_capacity: usize,
    scale_capacity: usize,
    value_capacity: usize,
    weight_capacity: usize,
    param_capacity: usize,
    seed_capacity: usize,
    draw_capacity: usize,
    index_capacity: usize,
    pub(in crate::knn) outcomes: DeviceBuffer<f32>,
    pub(in crate::knn) variances: DeviceBuffer<f32>,
    pub(in crate::knn) scales: DeviceBuffer<f32>,
    pub(in crate::knn) weights: DeviceBuffer<f32>,
    pub(in crate::knn) params: DeviceBuffer<BatchValue>,
    pub(in crate::knn) seeds: DeviceBuffer<u64>,
    pub(in crate::knn) draws: DeviceBuffer<f64>,
    pub(in crate::knn) l2: DeviceBuffer<f32>,
    pub(in crate::knn) means: DeviceBuffer<f32>,
    pub(in crate::knn) errors: DeviceBuffer<f32>,
    pub(in crate::knn) epistemic: DeviceBuffer<f32>,
    pub(in crate::knn) aleatoric: DeviceBuffer<f32>,
    pub(in crate::knn) indices: DeviceBuffer<u32>,
}

impl PosteriorScratch {
    pub(in crate::knn) fn new(stream: &CudaStream) -> CudaResult<Self> {
        Ok(Self {
            outcome_capacity: 1,
            variance_capacity: 1,
            scale_capacity: 1,
            value_capacity: 1,
            weight_capacity: 1,
            param_capacity: 1,
            seed_capacity: 1,
            draw_capacity: 1,
            index_capacity: 1,
            outcomes: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            variances: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            scales: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            weights: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            params: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            seeds: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            draws: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            l2: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            means: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            errors: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            epistemic: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            aleatoric: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
            indices: DeviceBuffer::zeroed(stream, 1).map_err(cuda_error)?,
        })
    }

    pub(in crate::knn) fn ensure(
        &mut self,
        stream: &CudaStream,
        outcomes: usize,
        variances: usize,
        scales: usize,
        values: usize,
        weights: usize,
        indices: usize,
    ) -> CudaResult<()> {
        let outcome_capacity = next_capacity(outcomes)?;
        let variance_capacity = next_capacity(variances)?;
        let scale_capacity = next_capacity(scales)?;
        let value_capacity = next_capacity(values)?;
        let weight_capacity = next_capacity(weights)?;
        let index_capacity = next_capacity(indices)?;
        if outcome_capacity > self.outcome_capacity {
            self.outcomes = DeviceBuffer::zeroed(stream, outcome_capacity).map_err(cuda_error)?;
            self.outcome_capacity = outcome_capacity;
        }
        if variance_capacity > self.variance_capacity {
            self.variances = DeviceBuffer::zeroed(stream, variance_capacity).map_err(cuda_error)?;
            self.variance_capacity = variance_capacity;
        }
        if scale_capacity > self.scale_capacity {
            self.scales = DeviceBuffer::zeroed(stream, scale_capacity).map_err(cuda_error)?;
            self.scale_capacity = scale_capacity;
        }
        if value_capacity > self.value_capacity {
            self.l2 = DeviceBuffer::zeroed(stream, value_capacity).map_err(cuda_error)?;
            self.means = DeviceBuffer::zeroed(stream, value_capacity).map_err(cuda_error)?;
            self.errors = DeviceBuffer::zeroed(stream, value_capacity).map_err(cuda_error)?;
            self.epistemic = DeviceBuffer::zeroed(stream, value_capacity).map_err(cuda_error)?;
            self.aleatoric = DeviceBuffer::zeroed(stream, value_capacity).map_err(cuda_error)?;
            self.value_capacity = value_capacity;
        }
        if weight_capacity > self.weight_capacity {
            self.weights = DeviceBuffer::zeroed(stream, weight_capacity).map_err(cuda_error)?;
            self.weight_capacity = weight_capacity;
        }
        if index_capacity > self.index_capacity {
            self.indices = DeviceBuffer::zeroed(stream, index_capacity).map_err(cuda_error)?;
            self.index_capacity = index_capacity;
        }
        Ok(())
    }

    pub(in crate::knn) fn sync(
        &mut self,
        stream: &CudaStream,
        outcomes: &[f32],
        scales: &[f32],
    ) -> CudaResult<()> {
        copy_prefix(&self.outcomes, outcomes, stream)?;
        copy_prefix(&self.scales, scales, stream)
    }

    pub(in crate::knn) fn sync_variances(
        &mut self,
        stream: &CudaStream,
        variances: Option<&[f32]>,
    ) -> CudaResult<()> {
        if let Some(values) = variances {
            copy_prefix(&self.variances, values, stream)?;
        }
        Ok(())
    }

    pub(super) fn ensure_params(&mut self, stream: &CudaStream, count: usize) -> CudaResult<()> {
        let capacity = next_capacity(count)?;
        if capacity > self.param_capacity {
            self.params = DeviceBuffer::zeroed(stream, capacity).map_err(cuda_error)?;
            self.param_capacity = capacity;
        }
        Ok(())
    }

    pub(super) fn sync_params(
        &mut self,
        stream: &CudaStream,
        values: &[BatchValue],
    ) -> CudaResult<()> {
        copy_prefix(&self.params, values, stream)
    }

    pub(super) fn ensure_draws(
        &mut self,
        stream: &CudaStream,
        seed_count: usize,
        draw_count: usize,
    ) -> CudaResult<()> {
        let seed_capacity = next_capacity(seed_count)?;
        let draw_capacity = next_capacity(draw_count)?;
        if seed_capacity > self.seed_capacity {
            self.seeds = DeviceBuffer::zeroed(stream, seed_capacity).map_err(cuda_error)?;
            self.seed_capacity = seed_capacity;
        }
        if draw_capacity > self.draw_capacity {
            self.draws = DeviceBuffer::zeroed(stream, draw_capacity).map_err(cuda_error)?;
            self.draw_capacity = draw_capacity;
        }
        Ok(())
    }

    pub(super) fn sync_seeds(&mut self, stream: &CudaStream, seeds: &[u64]) -> CudaResult<()> {
        copy_prefix(&self.seeds, seeds, stream)
    }
}
