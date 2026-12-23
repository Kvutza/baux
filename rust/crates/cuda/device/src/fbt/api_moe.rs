use cuda_core::{
    CudaStream, DeviceBuffer, KernelLaunchContract, LaunchContractError, PreparedLaunch,
};

use super::fbt_model::LoadedModule;
use super::tail::fbt_tail;
use crate::fbt_types::{FbtShape, MoeShape, RouteShape};

impl LoadedModule {
    pub fn prepare_embed_packed(
        &self,
        config: <fbt_tail::__embed_packed_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__embed_packed_CudaKernel>, LaunchContractError> {
        self.tail.prepare_embed_packed(config)
    }

    pub fn embed_packed(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__embed_packed_CudaKernel>,
        weights: &DeviceBuffer<f32>,
        tokens: &DeviceBuffer<u32>,
        output: &mut DeviceBuffer<f32>,
        shape: FbtShape,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .embed_packed(stream, prepared, weights, tokens, output, shape)
    }

    pub fn prepare_residual(
        &self,
        config: <fbt_tail::__residual_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__residual_CudaKernel>, LaunchContractError> {
        self.tail.prepare_residual(config)
    }

    pub fn residual(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__residual_CudaKernel>,
        input: &DeviceBuffer<f32>,
        branch: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        elements: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .residual(stream, prepared, input, branch, output, elements)
    }

    pub fn prepare_rms(
        &self,
        config: <fbt_tail::__rms_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__rms_CudaKernel>, LaunchContractError> {
        self.tail.prepare_rms(config)
    }

    pub fn rms(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__rms_CudaKernel>,
        input: &DeviceBuffer<f32>,
        weight: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        shape: FbtShape,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .rms(stream, prepared, input, weight, output, shape)
    }

    pub fn prepare_routed_activate(
        &self,
        config: <fbt_tail::__routed_activate_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__routed_activate_CudaKernel>, LaunchContractError> {
        self.tail.prepare_routed_activate(config)
    }

    pub fn routed_activate(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__routed_activate_CudaKernel>,
        projection: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        rows: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .routed_activate(stream, prepared, projection, output, rows)
    }

    pub fn prepare_routetopk(
        &self,
        config: <fbt_tail::__routetopk_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__routetopk_CudaKernel>, LaunchContractError> {
        self.tail.prepare_routetopk(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn routetopk(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__routetopk_CudaKernel>,
        scores_input: &DeviceBuffer<f32>,
        experts_output: &mut DeviceBuffer<u32>,
        weights_output: &mut DeviceBuffer<f32>,
        margin_output: &mut DeviceBuffer<f32>,
        shape: RouteShape,
    ) -> Result<(), LaunchContractError> {
        self.tail.routetopk(
            stream,
            prepared,
            scores_input,
            experts_output,
            weights_output,
            margin_output,
            shape,
        )
    }

    pub fn prepare_mhc_update(
        &self,
        config: <fbt_tail::__mhc_update_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__mhc_update_CudaKernel>, LaunchContractError> {
        self.tail.prepare_mhc_update(config)
    }

    pub fn mhc_update(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__mhc_update_CudaKernel>,
        streams: &mut DeviceBuffer<f32>,
        branch: &DeviceBuffer<f32>,
        coefficients: &DeviceBuffer<f32>,
        rows: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .mhc_update(stream, prepared, streams, branch, coefficients, rows)
    }

    pub fn prepare_combine_mhc(
        &self,
        config: <fbt_tail::__combine_mhc_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__combine_mhc_CudaKernel>, LaunchContractError> {
        self.tail.prepare_combine_mhc(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn combine_mhc(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__combine_mhc_CudaKernel>,
        route_weights: &DeviceBuffer<f32>,
        packed_rows: &DeviceBuffer<u32>,
        routed_output: &DeviceBuffer<f32>,
        shared_output: &DeviceBuffer<f32>,
        coefficients: &DeviceBuffer<f32>,
        streams: &mut DeviceBuffer<f32>,
        route_shape: RouteShape,
        moe_shape: MoeShape,
    ) -> Result<(), LaunchContractError> {
        self.tail.combine_mhc(
            stream,
            prepared,
            route_weights,
            packed_rows,
            routed_output,
            shared_output,
            coefficients,
            streams,
            route_shape,
            moe_shape,
        )
    }

    pub fn prepare_convert_check(
        &self,
        config: <fbt_tail::__convert_check_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__convert_check_CudaKernel>, LaunchContractError> {
        self.tail.prepare_convert_check(config)
    }

    pub fn convert_check(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__convert_check_CudaKernel>,
        input: &DeviceBuffer<f32>,
        narrowed: &mut DeviceBuffer<u16>,
        widened: &mut DeviceBuffer<u32>,
        count: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .convert_check(stream, prepared, input, narrowed, widened, count)
    }
}
