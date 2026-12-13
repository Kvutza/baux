use cuda_core::{
    CudaStream, DeviceBuffer, KernelLaunchContract, LaunchContractError, PreparedLaunch,
};

use super::fbt_model::LoadedModule;
use super::tail::fbt_tail;
use crate::fbt_types::PisaShape;

impl LoadedModule {
    pub fn prepare_pisa_select(
        &self,
        config: <fbt_tail::__pisa_select_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__pisa_select_CudaKernel>, LaunchContractError> {
        self.tail.prepare_pisa_select(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pisa_select(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__pisa_select_CudaKernel>,
        qkv: &DeviceBuffer<f32>,
        kv: &DeviceBuffer<f32>,
        pyramid: &DeviceBuffer<f32>,
        blocks: &mut DeviceBuffer<u32>,
        shape: PisaShape,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .pisa_select(stream, prepared, qkv, kv, pyramid, blocks, shape)
    }

    pub fn prepare_pisa_shadow_refine(
        &self,
        config: <fbt_tail::__pisa_shadow_refine_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__pisa_shadow_refine_CudaKernel>, LaunchContractError>
    {
        self.tail.prepare_pisa_shadow_refine(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pisa_shadow_refine(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__pisa_shadow_refine_CudaKernel>,
        qkv: &DeviceBuffer<f32>,
        kv: &DeviceBuffer<f32>,
        pyramid: &DeviceBuffer<f32>,
        incumbent: &DeviceBuffer<u32>,
        blocks: &mut DeviceBuffer<u32>,
        visit_offset: u32,
        shape: PisaShape,
    ) -> Result<(), LaunchContractError> {
        self.tail.pisa_shadow_refine(
            stream,
            prepared,
            qkv,
            kv,
            pyramid,
            incumbent,
            blocks,
            visit_offset,
            shape,
        )
    }

    pub fn prepare_pisa_attention(
        &self,
        config: <fbt_tail::__pisa_attention_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__pisa_attention_CudaKernel>, LaunchContractError> {
        self.tail.prepare_pisa_attention(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pisa_attention(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__pisa_attention_CudaKernel>,
        qkv: &DeviceBuffer<f32>,
        kv: &DeviceBuffer<f32>,
        blocks: &DeviceBuffer<u32>,
        output: &mut DeviceBuffer<f32>,
        shape: PisaShape,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .pisa_attention(stream, prepared, qkv, kv, blocks, output, shape)
    }

    pub fn prepare_pisa_multihead(
        &self,
        config: <fbt_tail::__pisa_multihead_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__pisa_multihead_CudaKernel>, LaunchContractError> {
        self.tail.prepare_pisa_multihead(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pisa_multihead(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__pisa_multihead_CudaKernel>,
        qkv: &DeviceBuffer<f32>,
        kv: &DeviceBuffer<f32>,
        blocks: &DeviceBuffer<u32>,
        output: &mut DeviceBuffer<f32>,
        shape: PisaShape,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .pisa_multihead(stream, prepared, qkv, kv, blocks, output, shape)
    }

    pub fn prepare_cache_leaves(
        &self,
        config: <fbt_tail::__cache_leaves_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__cache_leaves_CudaKernel>, LaunchContractError> {
        self.tail.prepare_cache_leaves(config)
    }

    pub fn cache_leaves(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__cache_leaves_CudaKernel>,
        kv: &DeviceBuffer<f32>,
        tree: &mut DeviceBuffer<f32>,
        first: u32,
        count: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .cache_leaves(stream, prepared, kv, tree, first, count)
    }

    pub fn prepare_cache_split(
        &self,
        config: <fbt_tail::__cache_split_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__cache_split_CudaKernel>, LaunchContractError> {
        self.tail.prepare_cache_split(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cache_split(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__cache_split_CudaKernel>,
        qkv: &DeviceBuffer<f32>,
        queries: &mut DeviceBuffer<f32>,
        kv: &mut DeviceBuffer<f32>,
        rows: u32,
        first: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .cache_split(stream, prepared, qkv, queries, kv, rows, first)
    }

    pub fn prepare_cache_ancestors(
        &self,
        config: <fbt_tail::__cache_ancestors_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__cache_ancestors_CudaKernel>, LaunchContractError> {
        self.tail.prepare_cache_ancestors(config)
    }

    pub fn cache_ancestors(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__cache_ancestors_CudaKernel>,
        tree: &mut DeviceBuffer<f32>,
        leaves: u32,
        first: u32,
        end: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .cache_ancestors(stream, prepared, tree, leaves, first, end)
    }

    pub fn prepare_cache_parents(
        &self,
        config: <fbt_tail::__cache_parents_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__cache_parents_CudaKernel>, LaunchContractError> {
        self.tail.prepare_cache_parents(config)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cache_parents(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__cache_parents_CudaKernel>,
        tree: &mut DeviceBuffer<f32>,
        child: u32,
        parent: u32,
        first: u32,
        count: u32,
    ) -> Result<(), LaunchContractError> {
        self.tail
            .cache_parents(stream, prepared, tree, child, parent, first, count)
    }

    pub fn prepare_pisaupper(
        &self,
        config: <fbt_tail::__pisaupper_CudaKernel as KernelLaunchContract>::Config,
    ) -> Result<PreparedLaunch<fbt_tail::__pisaupper_CudaKernel>, LaunchContractError> {
        self.tail.prepare_pisaupper(config)
    }

    pub fn pisaupper(
        &self,
        stream: &CudaStream,
        prepared: &PreparedLaunch<fbt_tail::__pisaupper_CudaKernel>,
        pyramid: &mut DeviceBuffer<f32>,
        shape: PisaShape,
    ) -> Result<(), LaunchContractError> {
        self.tail.pisaupper(stream, prepared, pyramid, shape)
    }
}
