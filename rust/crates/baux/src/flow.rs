//! Functional `scan_step` and `pmap_branches` trajectory combinators over
//! [`TypedOptimizer`].

use ndarray::Array2;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::error::ENNError;
use crate::hash::AffineKey;
use crate::sense::ObjectiveSense;
use crate::typestate::{Ready, TypedOptimizer};
use crate::unified_opt::OptBackend;

/// Per-step provenance and incumbent trace produced by [`scan_step`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepTrace {
    pub step: usize,
    pub digest: [u8; 32],
    pub best_y: Option<f64>,
}

/// Return tuple of [`scan_step`]: updated optimizer, next affine key, and
/// traces.
pub type ScanOutcome<O, B> = (TypedOptimizer<O, Ready, B>, AffineKey, Vec<StepTrace>);

/// Fold `steps` pure `(ask_step -> eval_fn -> tell_step)` rounds over `opt`
/// and `key`.
pub fn scan_step<O: ObjectiveSense, B: OptBackend, F>(
    mut opt: TypedOptimizer<O, Ready, B>,
    mut key: AffineKey,
    steps: usize,
    num_arms: usize,
    mut eval_fn: F,
) -> Result<ScanOutcome<O, B>, ENNError>
where
    F: FnMut(usize, &Array2<f64>) -> Result<Array2<f64>, ENNError>,
{
    let mut traces = Vec::with_capacity(steps);
    for step in 0..steps {
        let (pending, ticket, k_mid) = opt.ask_step(num_arms, key)?;
        let y = eval_fn(step, ticket.as_array())?;
        let (ready, k_next) = pending.tell_step(ticket, &y.view(), k_mid)?;
        traces.push(StepTrace {
            step,
            digest: ready.digest(),
            best_y: ready.best_y(),
        });
        opt = ready;
        key = k_next;
    }
    Ok((opt, key, traces))
}

/// Fork `opt` and split `key` across `branches` independent trajectories,
/// executing `branch_fn` in parallel via Rayon. Consumes `opt` as pure value
/// semantics.
pub fn pmap_branches<O: ObjectiveSense, B: OptBackend, F, R: Send>(
    opt: TypedOptimizer<O, Ready, B>,
    key: AffineKey,
    branches: usize,
    branch_fn: F,
) -> Result<Vec<R>, ENNError>
where
    F: Fn(usize, TypedOptimizer<O, Ready, B>, AffineKey) -> Result<R, ENNError> + Sync,
{
    if branches == 0 {
        return Ok(Vec::new());
    }
    let keys = key.split_n(branches);
    let mut items = Vec::with_capacity(branches);
    let mut opt_slot = Some(opt);
    for (idx, branch_key) in keys.into_iter().enumerate() {
        let branch_opt = if idx + 1 == branches {
            opt_slot.take().expect("last branch takes owned optimizer")
        } else {
            opt_slot.as_ref().expect("branch optimizer").clone()
        };
        items.push((idx, branch_opt, branch_key));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        items
            .into_par_iter()
            .map(|(idx, branch_opt, branch_key)| branch_fn(idx, branch_opt, branch_key))
            .collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        items
            .into_iter()
            .map(|(idx, branch_opt, branch_key)| branch_fn(idx, branch_opt, branch_key))
            .collect()
    }
}
