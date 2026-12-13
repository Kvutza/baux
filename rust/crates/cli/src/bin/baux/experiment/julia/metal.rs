//! Unified half-precision (`eval_half` / `eval_halves`) worker job runner and
//! objective policy helpers for Julia physics experiments.

#[cfg(test)]
use baux::config::ResidentEnnConfig;
use baux::config::{AcquisitionSpec, ObjectivePolicy, OptimizerSpec};

use crate::experiment::julia::config::Config;
#[cfg(test)]
use crate::experiment::julia::config::is_ocean;

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), test))]
#[path = "metal_job.rs"]
pub mod job;

pub struct SeedRun {
    pub rep: u32,
    pub seed: u64,
    pub init_err: f64,
    pub final_score: f64,
    pub final_err: f64,
    pub final_viol: f64,
    pub reduction_pct: f64,
    pub accepts: usize,
    pub elapsed_s: f64,
    pub worker_s: f64,
    pub best_scores: Vec<f64>,
    pub best_viols: Vec<f64>,
}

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
        baux_resident::resident_metal::engine::lhd_rows(seed, count, num_dim)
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

#[cfg(test)]
pub fn res_enn(
    cfg: &Config,
    cfg_opt: &baux::optimizer_config::OptimizerConfig,
    seed: u64,
) -> Result<ResidentEnnConfig, String> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let dim = if is_ocean(cfg) {
            let ny = cfg.ocean.ny.max(1);
            if cfg.ocean.task == "wind-mixing" {
                2 * cfg.ocean.nx * ny
            } else {
                cfg.ocean.nx * ny * cfg.ocean.nz * cfg.ocean.actuators
            }
        } else {
            1
        };
        let arms = cfg
            .optimizer
            .candidate_generation()
            .map_or(1, |cg| cg.arms.max(1));
        let single = matches!(cfg.optimizer, OptimizerSpec::SingleStateBo { .. });
        return baux_resident::resident_metal::engine::make_enn(
            cfg_opt,
            dim.max(1),
            arms,
            single,
            seed,
        )
        .map_err(|e| e.to_string());
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = (cfg, cfg_opt, seed);
        Err("resident Metal backend requires macOS + metal feature".into())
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
