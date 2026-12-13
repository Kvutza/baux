use cuda_core::{
    CudaStream, DeviceBuffer, KernelLaunchContract, LaunchContractError, PreparedLaunch,
};

use super::fbt_model::LoadedModule;
use super::tail::fbt_tail;
use crate::fbt_math::GaussianShape;
use crate::fbt_types::{FeedbackShape, Mhc4EncodeShape, ObjectiveStats, PairShape};

impl LoadedModule {
    pub fn prepare_mhc4_encode(
        &self,
        config: <fbt_tail::__mhc4_encode_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__mhc4_encode_CudaKernel>, LaunchContractError> {
        self.tail.prepare_mhc4_encode(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc4_encode(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__mhc4_encode_CudaKernel>,
        readout: &DeviceBuffer<f32>,
        tokens: &DeviceBuffer<u32>,
        positions: &DeviceBuffer<f32>,
        mask: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        shape: Mhc4EncodeShape,
    ) -> Result<(), LaunchContractError> {
        self.tail.mhc4_encode(
            stream, prepared, readout, tokens, positions, mask, output, shape,
        )
    }

    pub fn prepare_gaussian_fp16(
        &self,
        config: <fbt_tail::__gaussian_fp16_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__gaussian_fp16_CudaKernel>, LaunchContractError> {
        self.tail.prepare_gaussian_fp16(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_fp16(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__gaussian_fp16_CudaKernel>,
        base: &DeviceBuffer<f32>,
        scales: &DeviceBuffer<f32>,
        thresholds: &DeviceBuffer<u32>,
        widths: &DeviceBuffer<f32>,
        densities: &DeviceBuffer<f32>,
        candidate: &mut DeviceBuffer<f32>,
        status: &mut DeviceBuffer<u32>,
        shape: GaussianShape,
    ) -> Result<(), LaunchContractError> {
        self.tail.gaussian_fp16(
            stream, prepared, base, scales, thresholds, widths, densities, candidate, status, shape,
        )
    }

    pub fn prepare_proposal_status(
        &self,
        config: <fbt_tail::__proposal_status_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__proposal_status_CudaKernel>, LaunchContractError> {
        self.tail.prepare_proposal_status(config)
    }

    pub fn proposal_status(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__proposal_status_CudaKernel>,
        status: &DeviceBuffer<u32>,
        summary: &mut DeviceBuffer<u32>,
        blocks: u32,
        tensor: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .proposal_status(stream, prepared, status, summary, blocks, tensor)
    }

    pub fn prepare_patch_mean_nll(
        &self,
        config: <fbt_tail::__patch_mean_nll_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__patch_mean_nll_CudaKernel>, LaunchContractError> {
        self.tail.prepare_patch_mean_nll(config)
    }

    pub fn patch_mean_nll(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__patch_mean_nll_CudaKernel>,
        losses: &DeviceBuffer<f32>,
        patches: &mut DeviceBuffer<f32>,
        tokens: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .patch_mean_nll(stream, prepared, losses, patches, tokens)
    }

    pub fn prepare_mhc4_objective(
        &self,
        config: <fbt_tail::__mhc4_objective_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__mhc4_objective_CudaKernel>, LaunchContractError> {
        self.tail.prepare_mhc4_objective(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mhc4_objective(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__mhc4_objective_CudaKernel>,
        losses: &DeviceBuffer<f32>,
        generated: &DeviceBuffer<u32>,
        expected: &DeviceBuffer<u32>,
        output: &mut DeviceBuffer<ObjectiveStats>,
        baseline: &DeviceBuffer<f32>,
        shape: PairShape,
        patches: &mut DeviceBuffer<f32>,
    ) -> Result<(), LaunchContractError> {
        self.tail.mhc4_objective(
            stream, prepared, losses, generated, expected, output, baseline, shape, patches,
        )
    }

    pub fn prepare_feedback_shift(
        &self,
        config: <fbt_tail::__feedback_shift_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__feedback_shift_CudaKernel>, LaunchContractError> {
        self.tail.prepare_feedback_shift(config)
    }

    pub fn feedback_shift(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__feedback_shift_CudaKernel>,
        history: &DeviceBuffer<u16>,
        previous: &mut DeviceBuffer<u16>,
        fused: &mut DeviceBuffer<u32>,
        shape: FeedbackShape,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .feedback_shift(stream, prepared, history, previous, fused, shape)
    }

    pub fn prepare_feedback_norm(
        &self,
        config: <fbt_tail::__feedback_norm_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__feedback_norm_CudaKernel>, LaunchContractError> {
        self.tail.prepare_feedback_norm(config)
    }

    pub fn feedback_norm(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__feedback_norm_CudaKernel>,
        input: &DeviceBuffer<u16>,
        output: &mut DeviceBuffer<u16>,
        shape: FeedbackShape,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .feedback_norm(stream, prepared, input, output, shape)
    }

    pub fn prepare_feedback_combine(
        &self,
        config: <fbt_tail::__feedback_combine_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__feedback_combine_CudaKernel>, LaunchContractError> {
        self.tail.prepare_feedback_combine(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn feedback_combine(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__feedback_combine_CudaKernel>,
        value: &DeviceBuffer<u16>,
        logit: &DeviceBuffer<u16>,
        tokens: &DeviceBuffer<u16>,
        fused: &DeviceBuffer<u32>,
        output: &mut DeviceBuffer<u16>,
        shape: FeedbackShape,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .feedback_combine(stream, prepared, value, logit, tokens, fused, output, shape)
    }
}
