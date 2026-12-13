//! CUDA PTX `sm_80` device kernels for Bayesian Operator Expectation
//! Propagation (BO-EP), sharing `baux::semantics::abi::{GemmArg, EmArg}` with
//! Apple Metal and enforcing linear-modal `ptx::{InFlight, MmaTile}` +
//! `DisjointSlice` + `launch_contract` discipline.

mod attn_kv;
mod attn_q;
mod belief;
mod belief_diag;
mod belief_kron;
mod bgemm;
mod cast;
mod cell;
mod cgls;
mod cgls_route;
mod cgls_step;
mod chain;
mod cross;
mod gemm;
mod gemm_nt;
mod gemm_tn;
mod kron;
mod mod_belief;
mod mod_chain;
mod mod_gemm;
mod mod_readout;
mod mod_routed;
mod mod_solve;
mod rcell;
mod rcgls_gemm;
mod readout;
mod readout_gemm;
mod readout_gumbel;
mod readout_pg;
mod readout_tail;
mod readout_wide;
mod routed_grad;
mod routed_op;
mod routed_tile;
mod spd;

pub mod boep_kernels {
    use std::sync::Arc;

    use cuda_core::{CudaContext, CudaModule, DriverError};
    use cuda_host::EmbeddedModuleError;

    pub use super::mod_belief::belief_mod as belief;
    pub use super::mod_chain::chain_mod as chain;
    pub use super::mod_gemm::gemm_mod as gemm;
    pub use super::mod_readout::readout_mod as readout;
    pub use super::mod_routed::routed_mod as routed;
    pub use super::mod_solve::solve_mod as solve;

    #[derive(Clone, Debug)]
    pub struct LoadedModule {
        pub gemm: gemm::LoadedModule,
        pub belief: belief::LoadedModule,
        pub readout: readout::LoadedModule,
        pub solve: solve::LoadedModule,
        pub routed: routed::LoadedModule,
        pub chain: chain::LoadedModule,
    }

    impl LoadedModule {
        pub fn as_cuda_module(&self) -> &Arc<CudaModule> {
            self.gemm.as_cuda_module()
        }
    }

    pub unsafe fn load(ctx: &Arc<CudaContext>) -> Result<LoadedModule, EmbeddedModuleError> {
        unsafe { load_named(ctx, env!("CARGO_PKG_NAME")) }
    }

    pub unsafe fn load_named(
        ctx: &Arc<CudaContext>,
        name: &str,
    ) -> Result<LoadedModule, EmbeddedModuleError> {
        let gemm = unsafe { gemm::load_named(ctx, name)? };
        let raw = gemm.as_cuda_module().clone();
        Ok(LoadedModule {
            gemm,
            belief: unsafe { belief::from_module(raw.clone()) }
                .map_err(EmbeddedModuleError::Driver)?,
            readout: unsafe { readout::from_module(raw.clone()) }
                .map_err(EmbeddedModuleError::Driver)?,
            solve: unsafe { solve::from_module(raw.clone()) }
                .map_err(EmbeddedModuleError::Driver)?,
            routed: unsafe { routed::from_module(raw.clone()) }
                .map_err(EmbeddedModuleError::Driver)?,
            chain: unsafe { chain::from_module(raw) }.map_err(EmbeddedModuleError::Driver)?,
        })
    }

    pub unsafe fn from_module(module: Arc<CudaModule>) -> Result<LoadedModule, DriverError> {
        Ok(LoadedModule {
            gemm: unsafe { gemm::from_module(module.clone())? },
            belief: unsafe { belief::from_module(module.clone())? },
            readout: unsafe { readout::from_module(module.clone())? },
            solve: unsafe { solve::from_module(module.clone())? },
            routed: unsafe { routed::from_module(module.clone())? },
            chain: unsafe { chain::from_module(module)? },
        })
    }
}
