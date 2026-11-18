//! Typed `deser` schema and atomic JSON codec for BO-EP pretraining runs.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use deser::{Deserialize, Serialize};

use crate::artifact::json;
use crate::semantics::bayes_op::{BoepConfig, RunReport, StageTimings};

pub const BOEP_SCHEMA: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[deser(deny_unknown_fields)]
pub struct BoepStages {
    pub fwd_ms: f64,
    pub readout_ms: f64,
    pub op_inv_ms: f64,
    pub attn_ms: f64,
    pub shared_ms: f64,
    pub routed_ms: f64,
    pub update_ms: f64,
}

impl From<StageTimings> for BoepStages {
    fn from(s: StageTimings) -> Self {
        Self {
            fwd_ms: s.fwd_ms,
            readout_ms: s.readout_ms,
            op_inv_ms: s.op_inv_ms,
            attn_ms: s.attn_ms,
            shared_ms: s.shared_ms,
            routed_ms: s.routed_ms,
            update_ms: s.update_ms,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[deser(deny_unknown_fields)]
pub struct BoepRunRecord {
    pub schema_version: u32,
    pub backend: String,
    pub corpus: String,
    pub vocab: u32,
    pub seq_len: u32,
    pub chunk_rows: u32,
    pub rounds: u32,
    pub model_seed: u64,
    pub sample_seed: u64,
    pub initial_val: f64,
    pub final_val: f64,
    pub final_bpb: f64,
    pub final_four: f64,
    pub final_shuf: f64,
    pub ctx_gain: f64,
    pub attn_ko: f64,
    pub moe_ko: f64,
    pub avg_step_wall_ms: f64,
    pub elapsed_secs: f64,
    pub stages: Option<BoepStages>,
}

impl BoepRunRecord {
    #[must_use]
    pub fn from_report(
        backend: &str,
        corpus: &str,
        vocab: u32,
        chunk_rows: u32,
        cfg: &BoepConfig,
        report: &RunReport,
    ) -> Self {
        Self {
            schema_version: BOEP_SCHEMA,
            backend: backend.to_owned(),
            corpus: corpus.to_owned(),
            vocab,
            seq_len: cfg.seq_len,
            chunk_rows,
            rounds: cfg.rounds,
            model_seed: cfg.model_seed,
            sample_seed: cfg.sample_seed,
            initial_val: report.initial_val,
            final_val: report.final_val,
            final_bpb: report.final_bpb,
            final_four: report.final_four,
            final_shuf: report.final_shuf,
            ctx_gain: report.ctx_gain,
            attn_ko: report.attn_ko,
            moe_ko: report.moe_ko,
            avg_step_wall_ms: report.avg_step_wall_ms,
            elapsed_secs: report.elapsed_secs,
            stages: report.stages.map(BoepStages::from),
        }
    }

    pub fn write_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("tmp.{}.json", std::process::id()));
        let mut file = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        json::pretty_writer(&mut file, self).map_err(|e| format!("serialize boep run: {e}"))?;
        file.write_all(b"\n")
            .and_then(|()| file.sync_all())
            .map_err(|e| format!("flush {}: {e}", tmp.display()))?;
        fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
    }

    pub fn read_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boep_roundtrip() {
        let cfg = BoepConfig::seeded(42);
        let rep = RunReport {
            initial_val: 10.8,
            final_val: 4.9,
            final_bpb: 1.65,
            final_four: 5.1,
            final_shuf: 7.4,
            ctx_gain: 2.3,
            attn_ko: 1.8,
            moe_ko: 1.1,
            elapsed_secs: 12.5,
            avg_step_wall_ms: 82.0,
            stages: Some(StageTimings {
                fwd_ms: 14.0,
                readout_ms: 6.0,
                op_inv_ms: 0.7,
                attn_ms: 11.0,
                shared_ms: 7.0,
                routed_ms: 11.0,
                update_ms: 25.0,
            }),
        };
        let rec = BoepRunRecord::from_report("cuda-sm80", "slowrun", 50_257, 4096, &cfg, &rep);
        let encoded = json::pretty_string(&rec).expect("encode");
        let decoded: BoepRunRecord = json::from_str(&encoded).expect("decode");
        assert_eq!(decoded, rec);
    }
}
