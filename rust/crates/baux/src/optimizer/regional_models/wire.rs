//! Binary freeze/thaw serialization for `RegionalModels`.

use std::sync::Arc;

use crate::error::ENNError;
use crate::snapshot_io::{
    MAX_METRICS, MAX_OBS, MAX_REGIONS, WireReader, bad_state, write_bool, write_len, write_mat,
    write_word,
};

use super::RegionalModels;
use super::slot::SlotHistory;

fn read_history(reader: &mut WireReader<'_>, num_dim: usize) -> Result<SlotHistory, ENNError> {
    let chunk_count = reader.read_len(MAX_OBS)?;
    let mut hist = SlotHistory::default();
    for _ in 0..chunk_count {
        let x = reader.read_mat(MAX_OBS, num_dim, true)?;
        let y = reader.read_mat(x.nrows(), MAX_METRICS, true)?;
        if x.ncols() != num_dim || y.nrows() != x.nrows() || y.ncols() == 0 {
            return Err(bad_state("invalid ModelHistory chunk shape"));
        }
        let yvar = if reader.read_bool()? {
            let yv = reader.read_mat(x.nrows(), y.ncols(), true)?;
            if yv.shape() != y.shape() || yv.iter().any(|&v| v < 0.0) {
                return Err(bad_state("invalid ModelHistory yvar chunk"));
            }
            Some(yv)
        } else {
            None
        };
        let yvar_view = yvar.as_ref().map(|v| v.view());
        hist = hist.append(&x.view(), &y.view(), yvar_view.as_ref())?;
    }
    Ok(hist)
}

impl RegionalModels {
    pub(crate) fn freeze_models(&self, buf: &mut Vec<u8>) -> Result<(), ENNError> {
        write_len(buf, self.models.len());
        for slot in 0..self.models.len() {
            write_word(buf, self.generations[slot]);
            self.models[slot].freeze_surrogate(buf)?;
            let hist = &self.history[slot];
            if hist.is_empty() {
                write_len(buf, 0);
            } else {
                write_len(buf, 1);
                write_mat(buf, &hist.x.to_array());
                write_mat(buf, &hist.y.to_array());
                match &hist.yvar {
                    Some(yv) => {
                        write_bool(buf, true);
                        write_mat(buf, &yv.to_array());
                    }
                    None => write_bool(buf, false),
                }
            }
        }
        Ok(())
    }

    pub(crate) fn thaw_models(
        mut self,
        num_dim: usize,
        bytes: &[u8],
        pos: &mut usize,
    ) -> Result<Self, ENNError> {
        let mut reader = WireReader::from_slice(bytes, *pos);
        let slot_count = reader.read_len(MAX_REGIONS)?;
        if slot_count != self.models.len() {
            return Err(bad_state("frozen RegionalModels slot count mismatch"));
        }
        let mut new_models = Vec::new();
        new_models
            .try_reserve_exact(slot_count)
            .map_err(|_| bad_state("allocation failed"))?;
        let mut new_gens = Vec::new();
        new_gens
            .try_reserve_exact(slot_count)
            .map_err(|_| bad_state("allocation failed"))?;
        let mut new_hist = Vec::new();
        new_hist
            .try_reserve_exact(slot_count)
            .map_err(|_| bad_state("allocation failed"))?;

        for slot in 0..slot_count {
            let generation = reader.read_word()?;
            let slot_model = (self.factory)(slot, generation)?;
            let mut cur_pos = reader.position();
            let thawed_model = slot_model.with_thawed(bytes, &mut cur_pos)?;
            reader = WireReader::from_slice(bytes, cur_pos);
            let hist = read_history(&mut reader, num_dim)?;
            new_models.push(thawed_model);
            new_gens.push(generation);
            new_hist.push(hist);
        }

        if self.owned_disk
            && let Ok(old_models) = Arc::try_unwrap(std::mem::take(&mut self.models))
        {
            for (slot, model) in old_models.into_iter().enumerate() {
                if self.generations.get(slot) != new_gens.get(slot) && model.last_lease() {
                    let _ = model.cleared();
                }
            }
        }
        self.models = Arc::new(new_models);
        self.generations = Arc::new(new_gens);
        self.history = Arc::new(new_hist);
        *pos = reader.position();
        Ok(self)
    }

    pub(crate) fn hash_models(&self, buf: &mut Vec<u8>) {
        let _ = self.freeze_models(buf);
    }
}
