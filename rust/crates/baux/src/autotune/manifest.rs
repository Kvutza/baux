//! Deterministic SHA-256 seeding, static floating-point atomic audit (MSL +
//! PTX), and locked `ScheduleManifest` serialization across Metal 4 and CUDA.

use std::path::Path;

use sha2::{Digest, Sha256};

use crate::artifact::autotune::{read_manifest, write_manifest};
use crate::hash::AffineKey;
use crate::semantics::autotune::{HardwareProfile, OpFamily, ShapeContext};

/// Current on-disk wire format version for locked autotune manifests.
pub const MANIFEST_SCHEMA: u32 = 1;

/// Compute lowercase hex SHA-256 across ordered source or binary slices.
pub fn code_digest(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use core::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Derive a deterministic content-addressed [`AffineKey`] from `(hw, family,
/// shape, domain)` so identical hardware + code + shape always follows the
/// exact same search trajectory.
pub fn seed_key(
    hw: HardwareProfile,
    family: OpFamily,
    ctx: ShapeContext,
    domain: &[u8],
) -> AffineKey {
    let mut hasher = Sha256::new();
    hasher.update(b"baux-autotune-seed-v1");
    hasher.update(hw.tag().as_bytes());
    hasher.update([0u8]);
    hasher.update(family.tag().as_bytes());
    hasher.update([0u8]);
    hasher.update(ctx.n.to_le_bytes());
    hasher.update(ctx.d.to_le_bytes());
    hasher.update(ctx.batch.to_le_bytes());
    hasher.update(ctx.k.to_le_bytes());
    hasher.update(domain);
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    AffineKey::new(u64::from_le_bytes(bytes))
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

/// One locked, audited, parity-verified operator schedule inside a manifest.
#[derive(Clone, Debug, PartialEq, deser::Serialize, deser::Deserialize)]
pub struct ManifestEntry {
    pub op: String,
    pub family: String,
    pub n: u64,
    pub d: u64,
    pub batch: u64,
    pub k: u64,
    pub winner: String,
    pub regs: u32,
    pub smem: u32,
    pub spill_bytes: u32,
    pub fp_atomics: u32,
    pub parity_err: f64,
    pub floor_ns: f64,
    pub p50_ns: f64,
    pub p99_ns: f64,
    pub eff: f64,
}

/// Locked per-device autotune schedule manifest validated before training
/// starts.
#[derive(Clone, Debug, PartialEq, deser::Serialize, deser::Deserialize)]
pub struct ScheduleManifest {
    pub schema_version: u32,
    pub backend: String,
    pub device: String,
    pub arch: String,
    pub code_hash: String,
    pub entries: Vec<ManifestEntry>,
}

impl ScheduleManifest {
    pub fn new(backend: &str, device: &str, arch: &str, code_hash: &str) -> Self {
        Self {
            schema_version: MANIFEST_SCHEMA,
            backend: backend.to_owned(),
            device: device.to_owned(),
            arch: arch.to_owned(),
            code_hash: code_hash.to_owned(),
            entries: Vec::new(),
        }
    }

    /// Insert or replace an entry deterministically sorted by `(op, n, d,
    /// batch, k)`.
    #[must_use]
    pub fn upsert(mut self, entry: ManifestEntry) -> Self {
        if let Some(slot) = self.entries.iter_mut().find(|e| {
            e.op == entry.op
                && e.n == entry.n
                && e.d == entry.d
                && e.batch == entry.batch
                && e.k == entry.k
        }) {
            *slot = entry;
        } else {
            self.entries.push(entry);
        }
        self.entries.sort_by(|a, b| {
            a.op.cmp(&b.op)
                .then_with(|| a.n.cmp(&b.n))
                .then_with(|| a.d.cmp(&b.d))
                .then_with(|| a.batch.cmp(&b.batch))
                .then_with(|| a.k.cmp(&b.k))
        });
        self
    }

    pub fn lookup(&self, op: &str, ctx: ShapeContext) -> Option<&ManifestEntry> {
        self.entries.iter().find(|e| {
            e.op == op && e.n == ctx.n && e.d == ctx.d && e.batch == ctx.batch && e.k == ctx.k
        })
    }

    /// Verify schema, backend/arch/code_hash lock, and zero spills / FP
    /// atomics.
    pub fn verify_lock(&self, backend: &str, arch: &str, code_hash: &str) -> Result<(), String> {
        if self.schema_version != MANIFEST_SCHEMA {
            return Err(format!(
                "manifest schema {} != expected {MANIFEST_SCHEMA}",
                self.schema_version
            ));
        }
        if self.backend != backend || self.arch != arch {
            return Err(format!(
                "manifest target ({}, {}) != runtime ({backend}, {arch})",
                self.backend, self.arch
            ));
        }
        if self.code_hash != code_hash {
            return Err(format!(
                "manifest code_hash {} != runtime {code_hash} (re-run tuner)",
                self.code_hash
            ));
        }
        for e in &self.entries {
            if e.spill_bytes > 0 || e.fp_atomics > 0 {
                return Err(format!(
                    "manifest entry {} violates determinism gate (spill={}B, fp_atomics={})",
                    e.op, e.spill_bytes, e.fp_atomics
                ));
            }
        }
        Ok(())
    }
}

/// Write a deterministic JSON [`ScheduleManifest`] creating parent dirs if
/// needed.
pub fn save_manifest(path: &Path, manifest: &ScheduleManifest) -> Result<(), String> {
    let raw = deser_json::to_string(manifest).map_err(|e| e.to_string())?;
    write_manifest(path, &raw)
}

/// Load a JSON [`ScheduleManifest`] from disk.
pub fn load_manifest(path: &Path) -> Result<ScheduleManifest, String> {
    let raw = read_manifest(path)?;
    deser_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))
}
