use clap::{Subcommand, ValueEnum};
use std::path::{Path, PathBuf};

#[derive(Debug, PartialEq, Eq, Subcommand)]
pub enum RadarAction {
    /// Inspect and gate BO plus generation performance evidence.
    #[command(alias = "perf")]
    Performance {
        #[command(subcommand)]
        command: PerformanceAction,
    },
    /// Report pinned tools, latest upstream releases, and update purposes.
    Tools {
        /// Print the machine-readable evidence document.
        #[arg(long)]
        json: bool,
        /// Inventory only; skip upstream lookups.
        #[arg(long)]
        offline: bool,
    },
}

pub fn run(
    root: &Path,
    action: RadarAction,
    performance: impl FnOnce(&Path, PerformanceAction) -> Result<(), String>,
) -> Result<(), String> {
    match action {
        RadarAction::Performance { command } => performance(root, command),
        RadarAction::Tools { json, offline } => crate::tool_radar::run(root, json, offline),
    }
}

#[derive(Debug, PartialEq, Eq, Subcommand)]
pub enum PerformanceAction {
    /// Show a compact decision report or the complete evidence document.
    Show {
        /// Experiment whose exact workload is being certified.
        #[arg(default_value = "performance/configs/mhc4-1m-causal-1000.toml")]
        config: PathBuf,
        /// Accelerator lowering used by the experiment.
        #[arg(long, value_enum, default_value_t = PerformanceBackend::Metal)]
        backend: PerformanceBackend,
        /// Completed run directory supplying measured evidence.
        #[arg(long)]
        run: Option<PathBuf>,
        /// Print the complete machine-readable evidence document.
        #[arg(long)]
        json: bool,
    },
    /// Write a new measured baseline after a completed matching-source run.
    Record {
        #[arg(default_value = "performance/configs/mhc4-1m-causal-1000.toml")]
        config: PathBuf,
        #[arg(long, value_enum, default_value_t = PerformanceBackend::Metal)]
        backend: PerformanceBackend,
        /// Completed run directory produced by the current hot-path source.
        #[arg(long)]
        run: PathBuf,
        /// Baseline artifact to create or replace.
        #[arg(long, default_value = "performance/mhc4-1m-metal.json")]
        output: PathBuf,
    },
    /// Reject hot-path regressions against a measured baseline.
    Gate {
        #[arg(default_value = "performance/configs/mhc4-1m-causal-1000.toml")]
        config: PathBuf,
        #[arg(long, value_enum, default_value_t = PerformanceBackend::Metal)]
        backend: PerformanceBackend,
        /// Fresh completed run. Required only after the hot path changes.
        #[arg(long)]
        run: Option<PathBuf>,
        #[arg(long, default_value = "performance/mhc4-1m-metal.json")]
        baseline: PathBuf,
        /// Allowed p95 increase for noisy device measurements, as a percentage.
        #[arg(long, default_value_t = 5)]
        tolerance_percent: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PerformanceBackend {
    Metal,
    CudaOxide,
}

impl PerformanceBackend {
    pub fn name(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::CudaOxide => "cuda-oxide",
        }
    }
}
