//! Inspection, posterior evaluation, digest, and snapshot framing for
//! `CudaEngine`.

use ndarray::{Array1, Array2, ArrayView2};

use crate::error::ENNError;
use crate::hash::Key;
use crate::optimizer::{EvaluationId, HostCursor, Telemetry};
use crate::snapshot_io as sio;

use super::super::codec::{HostQuery, host_posterior, read_cursor, write_cursor};
use super::{CUDA_TAG, CudaDriver, CudaEngine};

impl CudaEngine {
    pub fn pending_ids(&self) -> Option<Vec<EvaluationId>> {
        if !self.identified {
            return None;
        }
        self.pending.as_ref().map(|p| p.ids.clone())
    }

    pub fn all_pending(&self) -> Option<Vec<EvaluationId>> {
        self.pending.as_ref().map(|p| p.ids.clone())
    }

    pub fn posterior_mu(&self, x: &ArrayView2<f64>) -> Result<Array2<f64>, ENNError> {
        let d = self.domain.num_dim();
        if x.ncols() != d {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), d],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if !self.has_surr {
            return Err(ENNError::InvalidParameter("No surrogate".into()));
        }
        let n = self.x_log.nrows();
        if n == 0 {
            return Err(ENNError::InvalidParameter("Surrogate not fitted".into()));
        }
        let uq = self.domain.to_unit(x);
        let ty = self.y_log.to_array();
        host_posterior(
            &self.x_log,
            &ty,
            None,
            &uq,
            d,
            HostQuery {
                k_eff: 10.min(n).max(1),
                epistemic: 0.05,
                aleatoric: 0.05,
                scale: 1.0,
                incumbent: self.best_idx.unwrap_or(0).min(n - 1),
                adaptive: false,
            },
        )
    }

    pub fn has_surrogate(&self) -> bool {
        self.has_surr
    }

    pub fn init_progress(&self) -> Option<(usize, usize)> {
        let done = self.x_log.nrows();
        if self.init_only || done < self.warmup_goal {
            Some((done, self.warmup_goal))
        } else {
            None
        }
    }

    pub fn telemetry(&self) -> &Telemetry {
        &self.telemetry
    }

    pub fn obs_count(&self) -> usize {
        self.x_log.nrows()
    }

    pub fn num_regions(&self) -> usize {
        self.num_regions
    }

    pub fn tr_length(&self) -> f64 {
        match &self.driver {
            CudaDriver::Single(tc) => tc.tr_length(),
            CudaDriver::Morbo { inner, .. } => inner.tr_length(),
            CudaDriver::Regional(rc) => rc.tr_length(),
        }
    }

    pub fn x_obs(&self) -> Option<Array2<f64>> {
        (!self.x_log.is_empty()).then(|| self.domain.from_unit(&self.x_log.to_array().view()))
    }

    pub fn y_obs(&self) -> Option<Array2<f64>> {
        (!self.y_log.is_empty()).then(|| self.y_log.to_array())
    }

    pub fn unit_incumbent(&self) -> Option<Array1<f64>> {
        self.best_idx.map(|idx| self.x_log.row_vec(idx))
    }

    pub fn incumbent_x(&self) -> Option<Array1<f64>> {
        self.unit_incumbent().map(|u| self.domain.natural_point(&u))
    }

    pub fn best_y(&self) -> Option<f64> {
        self.best_idx.map(|_| self.best_val)
    }

    pub fn bounds(&self) -> &Array2<f64> {
        self.domain.bounds()
    }

    pub fn num_dim(&self) -> usize {
        self.domain.num_dim()
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        let logs =
            self.x_log.shares_storage(&other.x_log) && self.y_log.shares_storage(&other.y_log);
        let drv = match (&self.driver, &other.driver) {
            (CudaDriver::Single(a), CudaDriver::Single(b)) => a.shares_storage(b),
            (CudaDriver::Morbo { inner: a, .. }, CudaDriver::Morbo { inner: b, .. }) => {
                a.shares_storage(b)
            }
            (CudaDriver::Regional(a), CudaDriver::Regional(b)) => a.shares_storage(b),
            _ => false,
        };
        logs && drv
    }

    pub fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(128);
        buf.extend_from_slice(b"CudaEngine");
        buf.extend_from_slice(&self.seed.to_le_bytes());
        buf.extend_from_slice(&self.step.to_le_bytes());
        let inner_d = match &self.driver {
            CudaDriver::Single(tc) => tc.digest(),
            CudaDriver::Morbo { inner, .. } => inner.digest(),
            CudaDriver::Regional(rc) => rc.digest(),
        };
        buf.extend_from_slice(&inner_d);
        crate::artifact::blake3::hash(&buf)
    }

    pub fn freeze_full(&self, host: Option<&HostCursor>) -> Result<Vec<u8>, ENNError> {
        if self.pending.is_some() {
            return Err(ENNError::InvalidParameter(
                "cannot freeze CudaEngine while evaluations are pending".into(),
            ));
        }
        let mut buf = Vec::with_capacity(256);
        sio::write_header(&mut buf);
        sio::write_byte(&mut buf, CUDA_TAG);
        sio::write_word(&mut buf, self.seed);
        sio::write_word(&mut buf, self.step);
        sio::write_word(&mut buf, self.next_id);
        sio::write_mat(&mut buf, &self.x_log.to_array());
        sio::write_mat(&mut buf, &self.y_log.to_array());
        write_cursor(&mut buf, host);
        sio::seal_frame(&mut buf);
        Ok(buf)
    }

    pub fn thaw_full(&self, bytes: &[u8]) -> Result<(Self, Option<HostCursor>), ENNError> {
        let mut r = sio::WireReader::open_frame(bytes)?;
        if r.read_byte()? != CUDA_TAG {
            return Err(sio::bad_state(
                "frozen state backend tag mismatch (expected Cuda)",
            ));
        }
        let seed = r.read_word()?;
        let step = r.read_word()?;
        let next_id = r.read_word()?;
        let x_arr = r.read_mat(sio::MAX_OBS, sio::MAX_DIM, true)?;
        let y_arr = r.read_mat(sio::MAX_OBS, sio::MAX_METRICS, true)?;
        let host = read_cursor(&mut r)?;
        r.finish()?;
        let mut fresh = Self::from_strategy(
            (*self.domain).clone(),
            (*self.config).clone(),
            self.strategy_snap.clone(),
            Key::new(seed),
        )?;
        if x_arr.nrows() > 0 {
            let (next_fresh, _) =
                fresh.tell(&x_arr.view(), &y_arr.view(), None, crate::hash::prng(seed))?;
            fresh = next_fresh;
        }
        fresh.step = step;
        fresh.next_id = next_id;
        Ok((fresh, host))
    }
}
