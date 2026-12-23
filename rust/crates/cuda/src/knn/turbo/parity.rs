use baux::semantics::neighbor::{DistanceMetric, RadiiTable, UncertaintyLaw, ard_dist};
use baux::semantics::optimizer::portfolio::RestartMemoryPolicy;

use super::region_spec::RegionalSpec;
use super::regional::RegionalCuda;
use super::single::TurboCuda;
use super::spec::{RadiiCache, TurboSpec};
use crate::capture::CudaResult;
use crate::knn::CudaKnnMode;

fn parity_bowl(rows: &[f32], dims: usize) -> Vec<f32> {
    rows.chunks_exact(dims)
        .map(|r| {
            let d2: f32 = r.iter().map(|&x| (x - 0.35) * (x - 0.35)).sum();
            1.0 / (1.0 + d2)
        })
        .collect()
}

fn check_radii(dims: usize) -> CudaResult<()> {
    let weights = vec![1.0_f32; dims];
    let mut rows = Vec::new();
    let mut slot = None;
    for step in 1..=4 {
        for r in 0..3 {
            let base = (step * 7 + r * 3) as f32 * 0.03;
            rows.extend_from_slice(&[base, 1.0 - base, (base * 1.7) % 1.0, (base * 0.5) % 1.0]);
        }
        let n = rows.len() / dims;
        let cached = RadiiCache::sync(&mut slot, &rows, n, dims, &weights, 3);
        let fresh = RadiiTable::build(n, 3, |i, j| {
            ard_dist::<f32>(
                &rows[i * dims..(i + 1) * dims],
                &rows[j * dims..(j + 1) * dims],
                &weights,
            )
        })
        .radii();
        if cached != fresh {
            return Err("RadiiCache incremental update drifted from full RadiiTable::build".into());
        }
    }
    Ok(())
}

fn check_metrics(dims: usize) -> CudaResult<()> {
    for (metric, law) in [
        (
            DistanceMetric::Conformal { local_k: 3 },
            UncertaintyLaw::BiasVariance,
        ),
        (
            DistanceMetric::Hyperbolic { local_k: 3 },
            UncertaintyLaw::Geometric,
        ),
        (
            DistanceMetric::Wasserstein { local_k: 3 },
            UncertaintyLaw::BiasVariance,
        ),
    ] {
        let mut spec = TurboSpec::for_dims(1337, dims);
        spec.num_candidates = 64;
        spec.num_arms = 2;
        spec.warmup_obs = 4;
        spec.metric = metric;
        spec.law = law;
        let mut host = TurboCuda::new(spec.clone())?;
        let mut gpu = TurboCuda::with_gpu(spec, CudaKnnMode::Kernel)?;
        for _ in 0..4 {
            let hp = host.ask()?;
            let gp = gpu.ask()?;
            if hp.rows.len() != gp.rows.len()
                || hp
                    .rows
                    .iter()
                    .zip(&gp.rows)
                    .any(|(a, b)| (a - b).abs() > 1.0e-5)
            {
                return Err(format!(
                    "TurboCuda GPU/host parity mismatch for {metric:?}/{law:?}"
                ));
            }
            let ys = parity_bowl(&hp.rows, dims);
            host.tell(&hp.rows, &ys, None)?;
            gpu.tell(&gp.rows, &ys, None)?;
        }
        if !gpu.has_radii() {
            return Err(format!("TurboCuda radii_cache stayed empty for {metric:?}"));
        }
    }
    Ok(())
}

fn check_regional(dims: usize) -> CudaResult<()> {
    let mut rspec = RegionalSpec::for_dims(901, dims, 3);
    rspec.base.num_candidates = 32;
    rspec.base.num_arms = 2;
    rspec.base.min_len = 0.5;
    rspec.base.failure_tol = Some(1);
    rspec.base.metric = DistanceMetric::Wasserstein { local_k: 3 };
    rspec.base.law = UncertaintyLaw::Geometric;
    rspec.memory = RestartMemoryPolicy::RetainRelevant;
    let mut reg = RegionalCuda::with_gpu(rspec, CudaKnnMode::Kernel)?;
    for step in 0..5 {
        let batches = reg.ask(2)?;
        for batch in batches {
            let mut ys = parity_bowl(&batch.proposal.rows, dims);
            if step >= 2 {
                ys.fill(-10.0);
            }
            reg.tell(batch.ticket, &batch.proposal.rows, &ys, None)?;
        }
    }
    if reg.len() != 10 {
        return Err(format!("RegionalCuda expected 10 rows, got {}", reg.len()));
    }
    Ok(())
}

/// Live GPU + host parity check for incremental `RadiiCache`, non-Euclidean
/// metrics (`Conformal`, `Hyperbolic`, `Wasserstein`), `UncertaintyLaw`
/// variants, and `RegionalCuda` restart cache invalidation.
pub fn turbo_parity() -> CudaResult<()> {
    let dims = 4;
    check_radii(dims)?;
    check_metrics(dims)?;
    check_regional(dims)
}
