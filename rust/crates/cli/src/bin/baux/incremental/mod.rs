//! Incremental execution engine for lowered studies, micro-batching, and
//! content-addressed Redb memoization.

use std::path::Path;

use baux::artifact::inc::{IncStore, default_dir};
use baux::artifact::json::{self, Value, json};
use baux::artifact::study::CompiledStudy;

pub mod broker;
pub mod digest;
pub mod engine;
pub mod fiber;
pub mod observer;
pub mod plot_web;
#[cfg(test)]
pub mod tests;

#[derive(Clone, Debug, Default)]
pub struct StudyExecOpts {
    pub rounds: Option<u32>,
    pub repetitions: Option<u32>,
    pub jobs: Option<usize>,
    pub device: Option<String>,
    pub seed: Option<u64>,
    pub arms: Vec<String>,
    pub tasks: Vec<String>,
    pub plan_only: bool,
    pub plot: bool,
    pub manifest_json: Option<String>,
}

fn is_supported(exp: &str) -> bool {
    matches!(
        exp,
        "tokamak-tokagym" | "tokamak-tcv" | "oceananigans" | "fuse"
    )
}

pub fn execute_study(
    root: &Path,
    mut study: CompiledStudy,
    opts: &StudyExecOpts,
) -> Result<Value, String> {
    study.apply_overrides(
        opts.rounds,
        opts.repetitions,
        opts.device.as_deref(),
        opts.seed,
    )?;
    if !opts.arms.is_empty() || !opts.tasks.is_empty() {
        study.filter_cells(&opts.arms, &opts.tasks)?;
    }
    for cell in &study.cells {
        if !is_supported(&cell.experiment) {
            return Err(format!(
                "incremental study engine does not support experiment '{}'",
                cell.experiment
            ));
        }
    }
    let store = IncStore::open(&default_dir(root))?;
    if opts.plan_only {
        let plan = engine::plan_execution(root, &store, &study)?;
        let val = json::to_value(&plan).map_err(|e| e.to_string())?;
        return Ok(json!({ "kind": "plan", "plan": val }));
    }
    let outputs = engine::run_study(
        root,
        &store,
        &study,
        opts.jobs,
        opts.plot,
        opts.manifest_json.as_deref(),
    )?;
    let val = json::to_value(&outputs).map_err(|e| e.to_string())?;
    Ok(json!({ "kind": "study", "runs": val }))
}
