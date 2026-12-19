//! Host wall-clock timing, `A/B/B/A` benchmarking, `AutotuneKey` caching,
//! static audit primitives, and filesystem persistence for autotune ledgers
//! and locked schedule manifests.

pub mod ab;
pub mod cache;

pub use ab::{
    AbVerdict, BenchConfig, BenchSample, compare_abba, compare_clean, compare_timed, measure_clean,
    measure_steady, measure_timed, summarize_ns, verdict,
};
pub use cache::{AutotuneKey, CacheRecord, TuneCache};

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// Static resource and determinism audit collected before parity or timing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuditStats {
    pub regs: u32,
    pub smem: u32,
    pub spill_bytes: u32,
    pub fp_atomics: u32,
}

/// Hard-gate rejection cause fed back to TuRBO-ENN as a cliff penalty.
#[derive(Clone, Debug, PartialEq)]
pub enum RejectReason {
    Spill(u32),
    Atomic(u32),
    Parity(f64),
    Build(String),
}

fn has_fpatomic(code: &str) -> bool {
    let ptx_fp = (code.contains("atom.") || code.contains("red."))
        && (code.contains(".add.f32")
            || code.contains(".add.f16")
            || code.contains(".add.bf16")
            || code.contains(".add.f64"));
    let msl_fp = code.contains("atomic_float")
        || code.contains("atomic<float>")
        || code.contains("atomic<half>")
        || code.contains("atomic<bfloat>");
    ptx_fp || msl_fp
}

/// Count non-deterministic floating-point atomic reductions in MSL or PTX text
/// (ignores `//` line comments).
pub fn count_atomics(src: &str) -> u32 {
    let mut hits = 0u32;
    for raw in src.lines() {
        let code = raw.split("//").next().unwrap_or("");
        if has_fpatomic(code) {
            hits = hits.saturating_add(1);
        }
    }
    hits
}

/// Measure wall-clock elapsed duration of `f` in nanoseconds.
pub fn elapsed_ns(f: impl FnOnce()) -> f64 {
    let t0 = Instant::now();
    f();
    t0.elapsed().as_nanos() as f64
}

/// Append one JSONL record line to `path`, creating parent directories as
/// needed.
pub fn append_jsonl(path: &Path, line: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    writeln!(f, "{line}").map_err(|e| format!("write {}: {e}", path.display()))
}

/// Write a serialized manifest string to `path`, creating parent directories as
/// needed.
pub fn write_manifest(path: &Path, raw: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(path, raw).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Read a serialized manifest string from `path`.
pub fn read_manifest(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))
}
