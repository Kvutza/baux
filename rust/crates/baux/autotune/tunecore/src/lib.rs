//! Cross-platform Contextual TuRBO-ENN auto-tuning engine, manifest locks,
//! and trace recording (`tunecore`).

pub use baux::artifact::autotune::{ab, cache};
mod csp_tune;
pub mod engine;
pub mod manifest;
pub mod surrogate;
pub mod trace;

pub use ab::{AbVerdict, BenchConfig, BenchSample, compare_abba, measure_steady};
pub use cache::{AutotuneKey, CacheRecord, TuneCache};
pub use engine::{AuditStats, Audited, ContextTuner, RejectReason, Tunable, TuneReport, Verified};
pub use manifest::{
    MANIFEST_SCHEMA, ManifestEntry, ScheduleManifest, code_digest, count_atomics, load_manifest,
    save_manifest, seed_key,
};
