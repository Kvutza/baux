//! Binary freeze/thaw and state hashing for `MultiTrustRegionState`.

use std::collections::HashSet;

use baux::semantics::optimizer::portfolio::{RegionSlotState, RegionTicket};

use crate::error::ENNError;
use crate::snapshot_io::{
    MAX_PENDING, MAX_REGIONS, WireReader, bad_state, write_arr, write_bool, write_byte, write_int,
    write_len, write_mat, write_real, write_word,
};

use super::{
    EvaluationId, EvaluationStatus, MultiTrustRegionState, PendingProposal, RegionProvenance,
};

fn read_counts(reader: &mut WireReader<'_>, nr: usize, label: &str) -> Result<Vec<i32>, ENNError> {
    let mut out = Vec::new();
    out.try_reserve_exact(nr)
        .map_err(|_| bad_state("allocation failed"))?;
    for _ in 0..nr {
        let c = reader.read_int()?;
        if c < 0 {
            return Err(bad_state(format!("negative multi-region {label}")));
        }
        out.push(c);
    }
    Ok(out)
}

fn read_slots(reader: &mut WireReader<'_>, nr: usize) -> Result<Vec<RegionSlotState>, ENNError> {
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(nr)
        .map_err(|_| bad_state("allocation failed"))?;
    for _ in 0..nr {
        let generation = reader.read_word()?;
        let pending_seq = if reader.read_bool()? {
            Some(reader.read_word()?)
        } else {
            None
        };
        slots.push(RegionSlotState {
            generation,
            pending_seq,
            trials: reader.read_word()?,
            mean: reader.read_finite()?,
            m2: reader.read_finite()?,
            best: reader.read_real()?,
        });
    }
    Ok(slots)
}

fn read_ids(reader: &mut WireReader<'_>, rows: usize) -> Result<Vec<EvaluationId>, ENNError> {
    let byte_len = rows
        .checked_mul(8)
        .ok_or_else(|| bad_state("pending ID byte overflow"))?;
    let id_bytes = reader.read_bytes(byte_len)?;
    let mut ids = Vec::new();
    ids.try_reserve_exact(rows)
        .map_err(|_| bad_state("allocation failed"))?;
    let mut seen = HashSet::new();
    seen.try_reserve(rows)
        .map_err(|_| bad_state("allocation failed"))?;
    for &chunk in id_bytes.as_chunks::<8>().0 {
        let val = u64::from_le_bytes(chunk);
        if !seen.insert(val) {
            return Err(bad_state("duplicate EvaluationId in frozen state"));
        }
        ids.push(EvaluationId(val));
    }
    Ok(ids)
}

fn read_arms(
    reader: &mut WireReader<'_>,
    rows: usize,
    nr: usize,
    next_ticket: u64,
    owner: u64,
) -> Result<Option<Vec<RegionProvenance>>, ENNError> {
    if !reader.read_bool()? {
        return Ok(None);
    }
    let mut arm_vec = Vec::new();
    arm_vec
        .try_reserve_exact(rows)
        .map_err(|_| bad_state("allocation failed"))?;
    for _ in 0..rows {
        let slot = reader.read_len(nr)?;
        if slot >= nr {
            return Err(bad_state("frozen arm slot out of range"));
        }
        let generation = reader.read_word()?;
        let seq = reader.read_word()?;
        let t_slot = reader.read_len(nr)?;
        let t_gen = reader.read_word()?;
        if t_slot != slot || t_gen != generation || seq < 1 || seq >= next_ticket {
            return Err(bad_state("inconsistent frozen arm provenance"));
        }
        arm_vec.push(RegionProvenance {
            slot,
            generation,
            ticket: RegionTicket::from_parts(owner, seq, t_slot, t_gen),
        });
    }
    Ok(Some(arm_vec))
}

fn read_outcomes(
    reader: &mut WireReader<'_>,
    rows: usize,
) -> Result<Vec<EvaluationStatus>, ENNError> {
    let mut outcomes = Vec::new();
    outcomes
        .try_reserve_exact(rows)
        .map_err(|_| bad_state("allocation failed"))?;
    for _ in 0..rows {
        let status = match reader.read_byte()? {
            0 => EvaluationStatus::Pending,
            1 => EvaluationStatus::Observed(reader.read_finite()?),
            2 => EvaluationStatus::Cancelled,
            _ => return Err(bad_state("invalid EvaluationStatus tag in frozen state")),
        };
        outcomes.push(status);
    }
    Ok(outcomes)
}

fn read_pending(
    reader: &mut WireReader<'_>,
    nr: usize,
    num_dim: usize,
    next_ticket: u64,
    owner: u64,
) -> Result<Option<PendingProposal>, ENNError> {
    if !reader.read_bool()? {
        return Ok(None);
    }
    let rows = reader.read_len(MAX_PENDING)?;
    if rows == 0 {
        return Err(bad_state("empty PendingProposal in frozen state"));
    }
    let ids = read_ids(reader, rows)?;
    let arms = read_arms(reader, rows, nr, next_ticket, owner)?;
    let x = reader.read_mat(rows, num_dim, true)?;
    if x.shape() != [rows, num_dim] {
        return Err(bad_state("frozen PendingProposal x shape mismatch"));
    }
    let outcomes = read_outcomes(reader, rows)?;
    let ordered_tell_allowed = reader.read_bool()?;
    Ok(Some(PendingProposal {
        ids,
        arms,
        x,
        outcomes,
        ordered_tell_allowed,
    }))
}

fn write_outcomes(outcomes: &[EvaluationStatus], buf: &mut Vec<u8>) {
    for outcome in outcomes {
        match *outcome {
            EvaluationStatus::Pending => write_byte(buf, 0),
            EvaluationStatus::Observed(v) => {
                write_byte(buf, 1);
                write_real(buf, v);
            }
            EvaluationStatus::Cancelled => write_byte(buf, 2),
        }
    }
}

impl MultiTrustRegionState {
    fn write_core(&self, buf: &mut Vec<u8>) {
        write_len(buf, self.num_regions);
        write_mat(buf, &self.centers);
        write_arr(buf, &self.lengths);
        for &c in &self.succ_counts {
            write_int(buf, c);
        }
        for &c in &self.fail_counts {
            write_int(buf, c);
        }
        for &a in &self.active_mask {
            write_bool(buf, a);
        }
        write_word(buf, self.ledger.next_ticket());
        for s in self.ledger.slots() {
            write_word(buf, s.generation);
            match s.pending_seq {
                Some(seq) => {
                    write_bool(buf, true);
                    write_word(buf, seq);
                }
                None => write_bool(buf, false),
            }
            write_word(buf, s.trials);
            write_real(buf, s.mean);
            write_real(buf, s.m2);
            write_real(buf, s.best);
        }
    }

    pub(crate) fn freeze_multi(&self, pending: Option<&PendingProposal>, buf: &mut Vec<u8>) {
        self.write_core(buf);
        let Some(prop) = pending else {
            write_bool(buf, false);
            return;
        };
        write_bool(buf, true);
        write_len(buf, prop.ids.len());
        for id in &prop.ids {
            write_word(buf, id.0);
        }
        match &prop.arms {
            None => write_bool(buf, false),
            Some(arms) => {
                write_bool(buf, true);
                for arm in arms {
                    write_len(buf, arm.slot);
                    write_word(buf, arm.generation);
                    write_word(buf, arm.ticket.sequence());
                    write_len(buf, arm.ticket.region.slot);
                    write_word(buf, arm.ticket.region.generation);
                }
            }
        }
        write_mat(buf, &prop.x);
        write_outcomes(&prop.outcomes, buf);
        write_bool(buf, prop.ordered_tell_allowed);
    }

    pub(crate) fn hash_multi(&self, pending: Option<&PendingProposal>, buf: &mut Vec<u8>) {
        self.write_core(buf);
        let Some(prop) = pending else {
            write_bool(buf, false);
            return;
        };
        write_bool(buf, true);
        write_len(buf, prop.ids.len());
        match &prop.arms {
            None => write_bool(buf, false),
            Some(arms) => {
                write_bool(buf, true);
                for arm in arms {
                    write_len(buf, arm.slot);
                    write_word(buf, arm.generation);
                    write_word(buf, arm.ticket.sequence());
                }
            }
        }
        write_mat(buf, &prop.x);
        write_outcomes(&prop.outcomes, buf);
        write_bool(buf, prop.ordered_tell_allowed);
    }

    pub(crate) fn thaw_multi(
        mut self,
        reader: &mut WireReader<'_>,
    ) -> Result<(Self, Option<PendingProposal>), ENNError> {
        let nr = reader.read_len(MAX_REGIONS)?;
        if nr != self.num_regions {
            return Err(bad_state("frozen multi-region count mismatch"));
        }
        let centers = reader.read_mat(nr, self.num_dim, true)?;
        if centers.shape() != [nr, self.num_dim] {
            return Err(bad_state("frozen multi-region centers shape mismatch"));
        }
        let lengths = reader.read_arr(nr, true)?;
        if lengths
            .iter()
            .any(|&l| l <= 0.0 || l > self.config.length.length_max)
        {
            return Err(bad_state("frozen multi-region lengths out of range"));
        }
        let succ_counts = read_counts(reader, nr, "succ_count")?;
        let fail_counts = read_counts(reader, nr, "fail_count")?;
        let mut active_mask = Vec::new();
        active_mask
            .try_reserve_exact(nr)
            .map_err(|_| bad_state("allocation failed"))?;
        for _ in 0..nr {
            active_mask.push(reader.read_bool()?);
        }
        let next_ticket = reader.read_word()?;
        let slots = read_slots(reader, nr)?;
        let (ledger, owner) = self
            .ledger
            .restore(next_ticket, &slots)
            .map_err(|e| bad_state(e.to_string()))?;
        self.ledger = ledger;
        let pending = read_pending(reader, nr, self.num_dim, next_ticket, owner)?;
        self.centers = centers;
        self.lengths = lengths;
        self.succ_counts = succ_counts;
        self.fail_counts = fail_counts;
        self.active_mask = active_mask;
        Ok((self, pending))
    }
}
