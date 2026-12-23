mod api_eval;
mod api_moe;
mod api_pisa;
mod core;
mod tail;

pub use crate::fbt_math::{
    GaussianShape, Mhc4Point, NeighborPoint, block_flags, half, half_bits, reduce_max, reduce_sum,
};
pub use crate::fbt_types::{
    FBT_THREADS, FbtShape, FeedbackShape, MatmulShape, Mhc4EncodeShape, MoeShape, ObjectiveShape,
    ObjectiveStats, PISA_CANDIDATES, PISA_GROUP_HEADS, PISA_HEAD_SCORES, PISA_QUERIES,
    PISA_ROUTING_QUERIES, PISA_SCORES, PISA_SELECTED, PISA_VALUES, PISA_WIDTH, PairShape,
    PisaShape, RouteShape, RoutedTile, ScoreStats, ShardStats, TILE, VOCAB, WaveShape,
};

pub mod fbt_model {
    use std::ops::Deref;
    use std::sync::Arc;

    use cuda_core::{CudaContext, CudaModule, DriverError};
    use cuda_host::EmbeddedModuleError;

    pub use super::core::fbt_core;
    pub use super::tail::fbt_tail;

    #[derive(Clone, Debug)]
    pub struct LoadedModule {
        pub core: fbt_core::LoadedModule,
        pub(super) tail: fbt_tail::LoadedModule,
    }

    impl Deref for LoadedModule {
        type Target = fbt_core::LoadedModule;

        fn deref(&self) -> &Self::Target {
            &self.core
        }
    }

    pub unsafe fn load(ctx: &Arc<CudaContext>) -> Result<LoadedModule, EmbeddedModuleError> {
        unsafe { load_named(ctx, env!("CARGO_PKG_NAME")) }
    }

    pub unsafe fn load_named(
        ctx: &Arc<CudaContext>,
        name: &str,
    ) -> Result<LoadedModule, EmbeddedModuleError> {
        let core = unsafe { fbt_core::load_named(ctx, name)? };
        let tail = unsafe { fbt_tail::from_module(core.as_cuda_module().clone()) }
            .map_err(EmbeddedModuleError::Driver)?;
        Ok(LoadedModule { core, tail })
    }

    pub unsafe fn from_module(module: Arc<CudaModule>) -> Result<LoadedModule, DriverError> {
        let core = unsafe { fbt_core::from_module(module.clone())? };
        let tail = unsafe { fbt_tail::from_module(module)? };
        Ok(LoadedModule { core, tail })
    }
}
