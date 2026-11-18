//! Family 1 (`OpFamily::Neighbor`) live `Tunable` target covering CPU `1T`,
//! CPU `MT`, Metal 4 (`KnnPlan` variants), and `BpannTuning` across `(N, D)`.

use std::sync::Arc;

use ndarray::Array2;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use crate::knn::driver::KnnPlan;
use crate::knn::exact_backend::ExactBackend;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use crate::knn::metal_index::MetalIndex;
use crate::neighbor_index::BpannTuning;
use crate::semantics::autotune::{
    HardwareProfile, NeighborRoute, NeighborSpec, OpFamily, ShapeContext, decode_neighbor,
};

use super::engine::{AuditStats, RejectReason, Tunable};

/// Compiled/initialized KNN execution backend for one [`NeighborSpec`].
pub struct NeighborHandle(NeighborBackend);

enum NeighborBackend {
    CpuSingle(Arc<ExactBackend>),
    CpuMulti(Arc<ExactBackend>),
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    Metal(MetalIndex),
}

/// Convert a contextual [`NeighborSpec`] into [`BpannTuning`] with zero
/// hardcoded `(N, D)` cutoffs.
pub fn spec_bpann(spec: NeighborSpec) -> BpannTuning {
    BpannTuning {
        index_max: spec.index_max as usize,
        exhaustive_limit: spec.exhaustive_cap as usize,
        skip_limit: spec.skip_cap as usize,
        soft_threshold: spec.soft_rows as usize,
        hard_threshold: spec.hard_rows as usize,
        ..BpannTuning::default()
    }
}

/// Live Family 1 target benchmarking CPU `1T`, CPU `MT`, and Metal 4 KNN
/// variants against exact CPU reference parity on real `(N, D)` data.
pub struct NeighborTarget {
    hw: HardwareProfile,
    train: Array2<f64>,
    queries: Array2<f64>,
    cpu: Arc<ExactBackend>,
    ref_dist: Array2<f64>,
    ref_idx: Array2<i64>,
    single_pool: rayon::ThreadPool,
}

impl NeighborTarget {
    pub fn new(
        hw: HardwareProfile,
        train: Array2<f64>,
        queries: Array2<f64>,
        k: usize,
    ) -> Result<Self, String> {
        let d = train.ncols();
        let cpu = Arc::new(ExactBackend::new(d, &train.view()).map_err(|e| format!("{e:?}"))?);
        let (ref_dist, ref_idx) = cpu
            .search(&queries.view(), k, k)
            .map_err(|e| format!("{e:?}"))?;
        let single_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            hw,
            train,
            queries,
            cpu,
            ref_dist,
            ref_idx,
            single_pool,
        })
    }

    pub fn shape(&self) -> ShapeContext {
        ShapeContext::new(
            self.train.nrows() as u64,
            self.train.ncols() as u64,
            self.queries.nrows() as u64,
            self.ref_idx.ncols() as u64,
        )
    }

    fn execute(
        &self,
        handle: &NeighborHandle,
        k: usize,
    ) -> Result<(Array2<f64>, Array2<i64>), String> {
        match &handle.0 {
            NeighborBackend::CpuSingle(cpu) => self
                .single_pool
                .install(|| cpu.search(&self.queries.view(), k, k))
                .map_err(|e| format!("{e:?}")),
            NeighborBackend::CpuMulti(cpu) => cpu
                .search(&self.queries.view(), k, k)
                .map_err(|e| format!("{e:?}")),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            NeighborBackend::Metal(metal) => metal
                .search(&self.queries.view(), k, k)
                .map_err(|e| format!("{e:?}")),
        }
    }
}

impl Tunable for NeighborTarget {
    type Spec = NeighborSpec;
    type Handle = NeighborHandle;

    fn family(&self) -> OpFamily {
        OpFamily::Neighbor
    }

    fn hw(&self) -> HardwareProfile {
        self.hw
    }

    fn action_dim(&self) -> usize {
        7
    }

    fn decode(&self, u: &[f64], ctx: ShapeContext) -> Self::Spec {
        let mut arr = [0.5; 7];
        for i in 0..7.min(u.len()) {
            arr[i] = u[i];
        }
        decode_neighbor(arr, ctx, self.hw)
    }

    fn tag(&self, spec: Self::Spec) -> String {
        format!(
            "{}:bt{}:cr{}:im{}:ex{}:sk{}",
            spec.route.tag(),
            spec.batch_tile,
            spec.chunk_rows,
            spec.index_max,
            spec.exhaustive_cap,
            spec.skip_cap
        )
    }

    fn audit(
        &self,
        spec: Self::Spec,
        _ctx: ShapeContext,
    ) -> Result<(Self::Handle, AuditStats), RejectReason> {
        let stats = AuditStats {
            regs: 0,
            smem: 0,
            spill_bytes: 0,
            fp_atomics: 0,
        };
        match spec.route {
            NeighborRoute::CpuSingle => Ok((
                NeighborHandle(NeighborBackend::CpuSingle(Arc::clone(&self.cpu))),
                stats,
            )),
            NeighborRoute::CpuMulti => Ok((
                NeighborHandle(NeighborBackend::CpuMulti(Arc::clone(&self.cpu))),
                stats,
            )),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            route => {
                let plan = metal_plan(route)?;
                let idx = MetalIndex::new_plan(self.train.ncols(), &self.train.view(), plan)
                    .map_err(|e| RejectReason::Build(format!("{e:?}")))?;
                Ok((NeighborHandle(NeighborBackend::Metal(idx)), stats))
            }
            #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
            route => Err(RejectReason::Build(format!(
                "route {} unavailable on host",
                route.tag()
            ))),
        }
    }

    fn verify(&self, handle: &Self::Handle, ctx: ShapeContext) -> Result<(), RejectReason> {
        let k = ctx.k.max(1) as usize;
        let (dist, idx) = self.execute(handle, k).map_err(RejectReason::Build)?;
        let mut max_err = 0.0_f64;
        for (a, b) in dist.iter().zip(self.ref_dist.iter()) {
            let denom = b.abs().max(1.0);
            max_err = max_err.max((a - b).abs() / denom);
        }
        if max_err > 1e-2 {
            return Err(RejectReason::Parity(max_err));
        }
        for q in 0..idx.nrows() {
            if idx[[q, 0]] != self.ref_idx[[q, 0]]
                && (dist[[q, 0]] - self.ref_dist[[q, 0]]).abs() > 1e-3
            {
                return Err(RejectReason::Parity(
                    (dist[[q, 0]] - self.ref_dist[[q, 0]]).abs(),
                ));
            }
        }
        Ok(())
    }

    fn run(&self, handle: &Self::Handle, ctx: ShapeContext) {
        let k = ctx.k.max(1) as usize;
        let _ = std::hint::black_box(self.execute(handle, k));
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn metal_plan(route: NeighborRoute) -> Result<KnnPlan, RejectReason> {
    match route {
        NeighborRoute::MetalSplit => Ok(KnnPlan::Split),
        NeighborRoute::MetalFused => Ok(KnnPlan::Fused),
        NeighborRoute::MetalTree => Ok(KnnPlan::Tree),
        NeighborRoute::MetalTiled => Ok(KnnPlan::Tiled),
        NeighborRoute::MetalSimd => Ok(KnnPlan::Simd),
        NeighborRoute::MetalGram => Ok(KnnPlan::Gram),
        other => Err(RejectReason::Build(format!(
            "non-metal route {}",
            other.tag()
        ))),
    }
}
