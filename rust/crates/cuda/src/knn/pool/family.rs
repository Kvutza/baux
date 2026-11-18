use std::sync::OnceLock;

use baux_cuda_device::{KNN_K, KNN_THREADS, KNN_WARPS};
use cuda_host::kernel_family::{
    KernelFamily, KernelFamilyId, KernelProblem, KernelSelector, KernelVariant,
    NoKernelSelectionCache, SelectionMode,
};

use crate::capture::CudaResult;
use crate::knn::WARP_DIM;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PoolKind {
    Direct,
    Rows,
    Warps,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PoolMeta {
    pub tile_rows: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PoolProblem {
    pub rows: usize,
    pub dims: usize,
    pub candidates: usize,
    pub arms: usize,
    pub neighbors: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PoolReject(pub &'static str);

impl std::fmt::Display for PoolReject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for PoolReject {}

pub type PoolVariant = KernelVariant<PoolKind, PoolKind, PoolMeta>;
pub type PoolFamily = KernelFamily<PoolKind, PoolKind, PoolMeta, 3>;

impl KernelProblem<PoolVariant> for PoolProblem {
    type Rejection = PoolReject;

    fn validate(&self, variant: &PoolVariant) -> Result<(), Self::Rejection> {
        if self.dims == 0 || self.candidates == 0 || self.arms == 0 || self.arms > self.candidates {
            return Err(PoolReject(
                "CUDA pool shape must have 1 <= arms <= candidates and dims > 0",
            ));
        }
        if self.neighbors == 0 {
            return if *variant.entry() == PoolKind::Direct {
                Ok(())
            } else {
                Err(PoolReject("NoSurrogate/warmup rounds use direct selection"))
            };
        }
        if *variant.entry() == PoolKind::Direct {
            return Err(PoolReject("ENN rounds require tiled neighbor scan"));
        }
        if self.rows == 0 || self.neighbors > KNN_K || self.neighbors > self.rows {
            return Err(PoolReject(
                "CUDA pool neighbor count exceeds history or KNN_K",
            ));
        }
        if variant.metadata().tile_rows == 0 {
            return Err(PoolReject("CUDA pool tile rows must be positive"));
        }
        Ok(())
    }
}

pub struct PoolSelector;

impl KernelSelector<PoolProblem, PoolVariant, PoolKind> for PoolSelector {
    type Error = std::convert::Infallible;

    fn select(
        &mut self,
        _family: KernelFamilyId,
        problem: &PoolProblem,
        _eligible: &[&PoolVariant],
    ) -> Result<PoolKind, Self::Error> {
        if problem.neighbors == 0 {
            Ok(PoolKind::Direct)
        } else if problem.dims >= WARP_DIM {
            Ok(PoolKind::Warps)
        } else {
            Ok(PoolKind::Rows)
        }
    }
}

pub fn pool_family() -> CudaResult<&'static PoolFamily> {
    static FAMILY: OnceLock<Result<PoolFamily, String>> = OnceLock::new();
    FAMILY
        .get_or_init(|| {
            KernelFamily::try_new(
                "baux/delayed-pool",
                1,
                [
                    KernelVariant::new(
                        PoolKind::Direct,
                        PoolKind::Direct,
                        PoolMeta { tile_rows: 0 },
                    ),
                    KernelVariant::new(
                        PoolKind::Rows,
                        PoolKind::Rows,
                        PoolMeta {
                            tile_rows: KNN_THREADS,
                        },
                    ),
                    KernelVariant::new(
                        PoolKind::Warps,
                        PoolKind::Warps,
                        PoolMeta {
                            tile_rows: KNN_WARPS,
                        },
                    ),
                ],
            )
            .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

pub fn select_pool(problem: &PoolProblem) -> CudaResult<(PoolKind, u32)> {
    let family = pool_family()?;
    let mut selector = PoolSelector;
    let mut cache = NoKernelSelectionCache;
    let chosen = family
        .select(problem, SelectionMode::Auto, &mut selector, &mut cache)
        .map_err(|error| error.to_string())?;
    Ok((
        *chosen.variant().entry(),
        chosen.variant().metadata().tile_rows,
    ))
}
