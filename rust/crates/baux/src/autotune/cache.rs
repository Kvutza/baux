//! Contextual `AutotuneKey` cache and persistent JSONL ledger with
//! nearest-neighbor `(log2 N, log2 D)` warm-starting.

use std::collections::HashMap;
use std::path::PathBuf;

use crate::artifact::autotune::append_jsonl;
use crate::semantics::autotune::{HardwareProfile, OpFamily, ShapeContext};

use super::ab::BenchSample;

/// Cache key partitioning `(hardware, family, log2-shape bucket)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AutotuneKey {
    pub hw: HardwareProfile,
    pub family: OpFamily,
    pub bucket: [u8; 4],
}

impl AutotuneKey {
    pub const fn new(hw: HardwareProfile, family: OpFamily, ctx: ShapeContext) -> Self {
        Self {
            hw,
            family,
            bucket: ctx.bucket_key(),
        }
    }
}

/// Verified cached winner for one [`AutotuneKey`].
#[derive(Clone, Debug)]
pub struct CacheRecord {
    pub key: AutotuneKey,
    pub shape: ShapeContext,
    pub action: Vec<f64>,
    pub sample: BenchSample,
    pub regs: u32,
    pub smem: u32,
}

/// In-memory O(1) cache plus optional append-only JSONL ledger on disk.
#[derive(Clone, Debug, Default)]
pub struct TuneCache {
    entries: HashMap<AutotuneKey, CacheRecord>,
    ledger: Option<PathBuf>,
}

impl TuneCache {
    pub fn memory() -> Self {
        Self::default()
    }

    pub fn with_ledger(path: impl Into<PathBuf>) -> Self {
        Self {
            entries: HashMap::new(),
            ledger: Some(path.into()),
        }
    }

    pub fn lookup(&self, key: &AutotuneKey) -> Option<&CacheRecord> {
        self.entries.get(key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Nearest verified action in `(log2 N, log2 D, log2 batch, log2 k)`
    /// context space for the same `(hw, family)` — avoids cold-starting when
    /// encountering a new `(N, D)` scale.
    pub fn nearest_action(
        &self,
        hw: HardwareProfile,
        family: OpFamily,
        ctx: ShapeContext,
    ) -> Option<&[f64]> {
        let target = ctx.context_vec(hw);
        self.entries
            .values()
            .filter(|rec| rec.key.hw == hw && rec.key.family == family)
            .min_by(|a, b| {
                let da = ctx_dist(&target, &a.shape.context_vec(hw));
                let db = ctx_dist(&target, &b.shape.context_vec(hw));
                da.total_cmp(&db)
            })
            .map(|rec| rec.action.as_slice())
    }

    /// Up to `k` nearest distinct verified actions in `(log2 N, log2 D,
    /// log2 batch, log2 k)` context space for the same `(hw, family)`, sorted
    /// by ascending `ctx_dist`.
    pub fn nearest_actions(
        &self,
        hw: HardwareProfile,
        family: OpFamily,
        ctx: ShapeContext,
        k: usize,
    ) -> Vec<&[f64]> {
        if k == 0 {
            return Vec::new();
        }
        let target = ctx.context_vec(hw);
        let mut ranked: Vec<(f64, [u8; 4], &[f64])> = self
            .entries
            .values()
            .filter(|rec| rec.key.hw == hw && rec.key.family == family)
            .map(|rec| {
                (
                    ctx_dist(&target, &rec.shape.context_vec(hw)),
                    rec.key.bucket,
                    rec.action.as_slice(),
                )
            })
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out: Vec<&[f64]> = Vec::with_capacity(k.min(ranked.len()));
        for (_, _, act) in ranked {
            if !out.iter().any(|seen| *seen == act) {
                out.push(act);
                if out.len() >= k {
                    break;
                }
            }
        }
        out
    }

    /// Insert or replace the cached winner and append to the JSONL ledger.
    #[must_use]
    pub fn store(mut self, record: CacheRecord, tag: &str) -> Self {
        if let Some(path) = &self.ledger {
            let _ = append_jsonl(path, &format_jsonl(&record, tag));
        }
        self.entries.insert(record.key, record);
        self
    }
}

fn ctx_dist(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let mut sum = 0.0;
    for i in 0..6 {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

fn format_jsonl(rec: &CacheRecord, tag: &str) -> String {
    let b = rec.key.bucket;
    format!(
        "{{\"hw\":\"{}\",\"family\":\"{}\",\"bucket\":[{},{},{},{}],\"n\":{},\"d\":{},\"batch\":{},\"k\":{},\"spec\":\"{}\",\"p50_ns\":{:.1},\"p99_ns\":{:.1},\"score_ns\":{:.1},\"regs\":{},\"smem\":{}}}",
        rec.key.hw.tag(),
        rec.key.family.tag(),
        b[0],
        b[1],
        b[2],
        b[3],
        rec.shape.n,
        rec.shape.d,
        rec.shape.batch,
        rec.shape.k,
        tag,
        rec.sample.p50_ns,
        rec.sample.p99_ns,
        rec.sample.score,
        rec.regs,
        rec.smem,
    )
}
