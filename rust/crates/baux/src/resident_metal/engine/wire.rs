//! Content-addressed digest and checkpoint freeze/thaw for `MetalEngine`.

use std::sync::Arc;

use super::{METAL_TAG, MetalEngine};
use crate::error::ENNError;
use crate::optimizer::{HostCursor, Telemetry};
use crate::scratch::ImLog;
use crate::snapshot_io::{
    MAX_DIM, MAX_METRICS, MAX_OBS, WireReader, bad_state, seal_frame, write_byte, write_header,
    write_mat, write_word,
};
use crate::unified_opt::codec::{read_cursor, write_cursor};

impl MetalEngine {
    pub fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(b"MetalEngine");
        for &v in self.domain.bounds().iter() {
            let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        buf.extend_from_slice(&self.seed.to_le_bytes());
        buf.extend_from_slice(&self.step.to_le_bytes());
        buf.extend_from_slice(&self.next_id.to_le_bytes());
        buf.extend_from_slice(&(self.x_log.nrows() as u64).to_le_bytes());
        for (_, chunk) in self.x_log.iter_chunks() {
            for &v in chunk.iter() {
                let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
                buf.extend_from_slice(&bits.to_le_bytes());
            }
        }
        buf.extend_from_slice(&(self.y_log.nrows() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.y_log.ncols() as u64).to_le_bytes());
        for (_, chunk) in self.y_log.iter_chunks() {
            for &v in chunk.iter() {
                let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
                buf.extend_from_slice(&bits.to_le_bytes());
            }
        }
        match &self.search {
            Some(s) => {
                buf.push(1);
                s.hash_state(&mut buf);
            }
            None => buf.push(0),
        }
        let mut p_ids = Vec::new();
        for g in self.pending.iter() {
            g.pending_ids(&mut p_ids);
        }
        buf.extend_from_slice(&(p_ids.len() as u64).to_le_bytes());
        for id in p_ids {
            buf.extend_from_slice(&id.0.to_le_bytes());
        }
        crate::artifact::blake3::hash(&buf)
    }

    pub fn freeze_full(&self, host: Option<&HostCursor>) -> Result<Vec<u8>, ENNError> {
        if !self.pending.is_empty() {
            return Err(ENNError::InvalidParameter(
                "cannot freeze MetalEngine while evaluations are pending; complete or cancel first"
                    .into(),
            ));
        }
        let mut buf = Vec::with_capacity(256);
        write_header(&mut buf);
        write_byte(&mut buf, METAL_TAG);
        write_word(&mut buf, self.seed);
        write_word(&mut buf, self.step);
        write_word(&mut buf, self.next_id);
        let x_arr = self.x_log.to_array();
        let y_arr = self.y_log.to_array();
        let yv_arr = self.yvar_log.to_array();
        write_mat(&mut buf, &x_arr);
        write_mat(&mut buf, &y_arr);
        write_mat(&mut buf, &yv_arr);
        write_cursor(&mut buf, host);
        seal_frame(&mut buf);
        Ok(buf)
    }

    pub fn thaw_full(&self, bytes: &[u8]) -> Result<(Self, Option<HostCursor>), ENNError> {
        let mut r = WireReader::open_frame(bytes)?;
        if r.read_byte()? != METAL_TAG {
            return Err(bad_state(
                "frozen state backend tag mismatch (expected Metal)",
            ));
        }
        let seed = r.read_word()?;
        let step = r.read_word()?;
        let next_id = r.read_word()?;
        let x_arr = r.read_mat(MAX_OBS, MAX_DIM, true)?;
        let y_arr = r.read_mat(MAX_OBS, MAX_METRICS, true)?;
        let yv_arr = r.read_mat(MAX_OBS, MAX_METRICS, true)?;
        if x_arr.nrows() > 0 && x_arr.ncols() != self.domain.num_dim() {
            return Err(bad_state("frozen MetalEngine dimension mismatch"));
        }
        let host = read_cursor(&mut r)?;
        r.finish()?;
        let mut fresh = Self {
            domain: Arc::clone(&self.domain),
            config: Arc::clone(&self.config),
            reg_spec: Arc::clone(&self.reg_spec),
            enn_res: self.enn_res,
            tr_cfg: self.tr_cfg,
            kernel: self.kernel,
            single_state: self.single_state,
            explicit_dist: self.explicit_dist,
            has_surr: self.has_surr,
            init_only: self.init_only,
            identified: self.identified,
            init_kind: self.init_kind,
            warmup_goal: self.warmup_goal,
            base_cands: self.base_cands,
            default_arms: self.default_arms,
            seed,
            step: 0,
            next_id: 0,
            policy: self.policy.clone(),
            search: None,
            warm_buf: Arc::new(Vec::new()),
            restarts: Arc::new(Vec::new()),
            slot_gen: Arc::new(vec![0; self.reg_spec.count.max(1)]),
            pending: Arc::new(Vec::new()),
            x_log: ImLog::with_cols(self.domain.num_dim()),
            y_log: ImLog::empty(),
            yvar_log: ImLog::empty(),
            best_idx: None,
            best_val: f64::NEG_INFINITY,
            best_row: Arc::clone(&self.best_row),
            telemetry: Telemetry::default(),
        };
        if x_arr.nrows() > 0 {
            let yv_opt = (yv_arr.dim() == y_arr.dim()).then_some(yv_arr.view());
            let (next_fresh, _) = fresh.tell(
                &x_arr.view(),
                &y_arr.view(),
                yv_opt.as_ref(),
                crate::hash::prng(seed),
            )?;
            fresh = next_fresh;
        }
        fresh.step = step;
        fresh.next_id = next_id;
        Ok((fresh, host))
    }
}
