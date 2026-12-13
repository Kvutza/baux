//! Self-Adjusting Compilation and Verification Engine grounded in Umut A.
//! Acar's RSP-tree change propagation (`[ABBA21]`, SPAA 2021) and adaptive
//! functional programming (`[ABH02]`, POPL 2002).

pub mod cli;
pub mod drive;
pub mod graph;
pub mod lex;
pub mod memo;
pub mod overlay;
pub mod parse;
pub mod rsp;
pub mod scan;
pub mod types;

#[cfg(test)]
mod tests;

pub use cli::{SacAction, run_cli};
pub use drive::{SacOpts, compute_plan, run_verify, run_watch, seed_store, select_crates};
pub use graph::{GraphReport, analyze};
pub use memo::MemoStore;
pub use types::{
    CRATES, CrateSpec, FileSnap, ItemKind, ItemNode, ItemVis, PlanStep, Regime, RunReport,
    StepReport,
};

/// Serialize any SAC report or plan to JSON using `baux_artifact::json`.
pub fn to_json<T: deser::Serialize>(value: &T) -> Result<String, String> {
    baux_artifact::json::to_string(value).map_err(|e| e.to_string())
}
