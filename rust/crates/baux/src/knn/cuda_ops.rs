//! CUDA-only posterior and conditional draw dispatch on [`KnnBackend`].

use ndarray::{Array3, ArrayView1, ArrayView2};

use super::KnnBackend;
use super::driver::{CudaParam, KnnBatch, KnnPosterior};
use crate::error::IndexError;

impl KnnBackend {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_posterior(
        &self,
        queries: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        scales: &ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
    ) -> Result<KnnPosterior, IndexError> {
        let Self::Cuda(inner) = self else {
            return Err(IndexError::InvalidParameter(
                "CUDA posterior requires IndexDriver::Cuda".to_string(),
            ));
        };
        inner.posterior(
            queries,
            outcomes,
            scales,
            input_k,
            used_k,
            skip,
            epistemic_scale,
            aleatoric_scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_weighted(
        &self,
        queries: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        observation_noise: bool,
    ) -> Result<crate::draw::DrawInternals, IndexError> {
        let Self::Cuda(inner) = self else {
            return Err(IndexError::InvalidParameter(
                "CUDA weighted posterior requires IndexDriver::Cuda".to_string(),
            ));
        };
        inner.weighted(
            queries,
            outcomes,
            variances,
            scales,
            input_k,
            used_k,
            skip,
            epistemic_scale,
            aleatoric_scale,
            observation_noise,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_batch(
        &self,
        queries: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ArrayView1<f64>,
        input_k: usize,
        skip: usize,
        values: &[CudaParam],
        observation_noise: bool,
    ) -> Result<KnnBatch, IndexError> {
        let Self::Cuda(inner) = self else {
            return Err(IndexError::InvalidParameter(
                "CUDA batch posterior requires IndexDriver::Cuda".to_string(),
            ));
        };
        inner.batch(
            queries,
            outcomes,
            variances,
            scales,
            input_k,
            skip,
            values,
            observation_noise,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_draws(
        &self,
        queries: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        observation_noise: bool,
        seeds: &[i64],
    ) -> Result<(Array3<f64>, Vec<Vec<usize>>), IndexError> {
        let Self::Cuda(inner) = self else {
            return Err(IndexError::InvalidParameter(
                "CUDA draws require IndexDriver::Cuda".to_string(),
            ));
        };
        inner.draws(
            queries,
            outcomes,
            variances,
            scales,
            input_k,
            used_k,
            skip,
            epistemic_scale,
            aleatoric_scale,
            observation_noise,
            seeds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cuda_conditional(
        &self,
        queries: &ArrayView2<f64>,
        extra_rows: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        observation_noise: bool,
    ) -> Result<crate::draw::DrawInternals, IndexError> {
        let Self::Cuda(inner) = self else {
            return Err(IndexError::InvalidParameter(
                "CUDA conditional posterior requires IndexDriver::Cuda".to_string(),
            ));
        };
        inner.conditional(
            queries,
            extra_rows,
            outcomes,
            variances,
            scales,
            input_k,
            used_k,
            skip,
            epistemic_scale,
            aleatoric_scale,
            observation_noise,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn condition_draws(
        &self,
        queries: &ArrayView2<f64>,
        extra_rows: &ArrayView2<f64>,
        outcomes: &ArrayView2<f64>,
        variances: Option<&ArrayView2<f64>>,
        scales: &ArrayView1<f64>,
        input_k: usize,
        used_k: usize,
        skip: usize,
        epistemic_scale: f64,
        aleatoric_scale: f64,
        observation_noise: bool,
        seeds: &[i64],
    ) -> Result<(Array3<f64>, Vec<Vec<usize>>), IndexError> {
        let Self::Cuda(inner) = self else {
            return Err(IndexError::InvalidParameter(
                "CUDA conditional draws require IndexDriver::Cuda".to_string(),
            ));
        };
        inner.conditional_draws(
            queries,
            extra_rows,
            outcomes,
            variances,
            scales,
            input_k,
            used_k,
            skip,
            epistemic_scale,
            aleatoric_scale,
            observation_noise,
            seeds,
        )
    }
}
