//! Half-precision LHD warmup and multi-objective policy helpers for Julia
//! physics experiments.

use baux::config::{AcquisitionSpec, ObjectivePolicy, OptimizerSpec};

use crate::experiment::julia::config::Config;

#[inline]
pub(crate) fn round_seed(seed: u64, round: usize) -> u64 {
    let tag = (round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    baux::semantics::random::splitmix64(seed ^ tag)
}

/// Generate `count` stratified Latin Hypercube Design (`LHD`) rows in `[0,
/// 1]^D` encoded as IEEE FP16 words via `DelayedPool::Lhd`.
pub fn lhd_batch(seed: u64, count: usize, num_dim: usize) -> Vec<Vec<u16>> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        metalopt::engine::lhd_rows(seed, count, num_dim)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let n = count.max(1);
        let key = baux::semantics::key::Key::new(seed);
        let mut out = Vec::with_capacity(n);
        for cand in 0..n {
            out.push(
                (0..num_dim)
                    .map(|j| baux::semantics::pool::lhd_half(key, cand, n, j))
                    .collect(),
            );
        }
        out
    }
}

pub(crate) fn objective_policy(cfg: &Config, n_obj: usize, seed: u64) -> Option<ObjectivePolicy> {
    if n_obj < 2 {
        return None;
    }
    if let Some(ref m) = cfg.morbo {
        let scales = if m.scales.len() == n_obj {
            m.scales.clone()
        } else {
            vec![1.0f32; n_obj]
        };
        let weights = if m.preferences.len() == n_obj {
            m.preferences.clone()
        } else {
            vec![1.0f32; n_obj]
        };
        return Some(ObjectivePolicy {
            acquisition: baux::config::ObjectiveAcquisition::Morbo {
                weights,
                regions: m.regions.max(1),
                alpha: m.alpha as f32,
                seed,
                rescalarize: m.rescalarize,
                clip: true,
            },
            scales,
        });
    }
    let scales = match &cfg.optimizer {
        OptimizerSpec::BayesianSearch {
            acquisition: AcquisitionSpec::Pareto { scales },
            ..
        } if scales.len() == n_obj => scales.clone(),
        _ => vec![1.0f32; n_obj],
    };
    Some(ObjectivePolicy {
        acquisition: baux::config::ObjectiveAcquisition::Pareto,
        scales,
    })
}
