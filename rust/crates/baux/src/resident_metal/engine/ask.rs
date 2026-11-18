//! Candidate proposal generation (`ask_halves`, `ask`, `ask_natural`) for
//! `MetalEngine`.

use std::sync::Arc;
use std::time::Instant;

use ndarray::Array2;

use super::super::{DeviceRow, RegionalProposal, RegionalSearch};
use super::{MetalEngine, PendingGroup, lhd_rows, random_rows, restart_seed};
use crate::config::InitStrategy;
use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::EvaluationId;
use crate::procedural_pool::ProceduralPoolConfig;
use crate::trials::RoundConfig;
use crate::unified_opt::codec::{ask_domain, decode_halves};

fn ask_retry(
    search: RegionalSearch,
    r_seed: u64,
    mut r_ask: RoundConfig,
) -> Result<(RegionalSearch, RegionalProposal), String> {
    let mut last_err = String::new();
    let current = search;
    for attempt in 0..4u64 {
        let s = r_seed.wrapping_add(attempt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        r_ask.acquisition.seed = s;
        match current.clone().ask(s, r_ask) {
            Ok((next_s, p)) => return Ok((next_s, p)),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

fn ask_warmup(
    mut engine: MetalEngine,
    num_arms: usize,
    draw_seed: u64,
    t0: Instant,
    rng: Prng,
) -> (MetalEngine, Vec<Vec<u16>>, Prng) {
    let num_dim = engine.domain.num_dim();
    let rows = match engine.init_kind {
        InitStrategy::LHD => lhd_rows(draw_seed, num_arms, num_dim),
        InitStrategy::Random => random_rows(draw_seed, num_arms, num_dim),
    };
    let p_mut = Arc::make_mut(&mut engine.pending);
    for r in &rows {
        let id = EvaluationId(engine.next_id);
        engine.next_id = engine.next_id.saturating_add(1);
        p_mut.push(PendingGroup::Warmup {
            id,
            half: r.clone(),
        });
    }
    engine.telemetry.dt_gen = t0.elapsed().as_secs_f64();
    engine.telemetry.num_candidates = num_arms;
    (engine, rows, rng)
}

fn ask_restarts(
    mut engine: MetalEngine,
    remaining: usize,
    draw_seed: u64,
    t0: Instant,
    rng: Prng,
) -> Result<(MetalEngine, Vec<Vec<u16>>, Prng), ENNError> {
    let s_ref = engine.search.as_ref().expect("search initialized");
    let r_mut = Arc::make_mut(&mut engine.restarts);
    let take_r = r_mut.len().min(remaining);
    let drained: Vec<(usize, u64)> = r_mut.drain(..take_r).collect();
    let mut flat_rows = Vec::with_capacity(take_r);
    let mut r_groups = Vec::with_capacity(drained.len());
    for (slot, gseq) in drained {
        let c_seed = restart_seed(draw_seed, slot, gseq);
        let row = s_ref
            .sample_center(slot, c_seed)
            .map_err(ENNError::InvalidParameter)?;
        let id = EvaluationId(engine.next_id);
        engine.next_id = engine.next_id.saturating_add(1);
        flat_rows.push(row.clone());
        r_groups.push(PendingGroup::Replace {
            slot,
            gseq,
            id,
            half: row,
        });
    }
    Arc::make_mut(&mut engine.pending).extend(r_groups);
    engine.telemetry.num_candidates = take_r;
    engine.telemetry.dt_gen = t0.elapsed().as_secs_f64();
    Ok((engine, flat_rows, rng))
}

fn count_idle(engine: &MetalEngine, s: &RegionalSearch) -> usize {
    (0..s.len())
        .filter(|&slot| {
            s.is_idle(slot)
                && !engine.restarts.iter().any(|&(rs, _)| rs == slot)
                && !engine
                    .pending
                    .iter()
                    .any(|g| matches!(g, PendingGroup::Replace { slot: ps, .. } if *ps == slot))
        })
        .count()
}

fn materialize_rows(
    s: &RegionalSearch,
    prop: &RegionalProposal,
    quota: usize,
    num_dim: usize,
) -> Result<(Vec<DeviceRow>, Vec<Vec<u16>>), ENNError> {
    if quota <= 1 {
        let buf = s.buffer(prop).map_err(ENNError::InvalidParameter)?;
        let ptr = buf.contents().cast::<u16>();
        let row = unsafe { std::slice::from_raw_parts(ptr, num_dim) }.to_vec();
        let drow = prop.proposal().device_row().clone();
        drop(buf);
        return Ok((vec![drow], vec![row]));
    }
    let batch = s
        .materialize_batch(prop)
        .map_err(ENNError::InvalidParameter)?;
    let take_n = quota.min(batch.len()).max(1);
    let mut hrs = Vec::with_capacity(take_n);
    let mut drs = Vec::with_capacity(take_n);
    for dev in batch.into_iter().take(take_n) {
        hrs.push(dev.read_u16().map_err(ENNError::InvalidParameter)?);
        drs.push(dev);
    }
    Ok((drs, hrs))
}

fn propose_slot(
    s: RegionalSearch,
    quota: usize,
    q_seed: u64,
    single_state: bool,
    base_cands: usize,
    ask_cfg: RoundConfig,
    num_dim: usize,
) -> Result<
    (
        RegionalSearch,
        RegionalProposal,
        Vec<DeviceRow>,
        Vec<Vec<u16>>,
        usize,
    ),
    ENNError,
> {
    let slots_per_arm = if single_state {
        1u32
    } else {
        base_cands.max(quota).div_ceil(quota).max(1) as u32
    };
    let pool = ProceduralPoolConfig {
        arms: quota as u32,
        candidates_per_arm: slots_per_arm,
    }
    .resolve_resident()
    .map_err(ENNError::InvalidParameter)?;
    let s = s.resize_idle(pool).map_err(ENNError::InvalidParameter)?;
    let (s, prop) = ask_retry(s, q_seed, ask_cfg).map_err(ENNError::InvalidParameter)?;
    let (dev_rows, host_rows) = materialize_rows(&s, &prop, quota, num_dim)?;
    Ok((s, prop, dev_rows, host_rows, pool.count() as usize))
}

impl MetalEngine {
    /// Propose `num_arms` candidate rows directly as IEEE FP16 `[0, 1]^D` `u16`
    /// vectors on the Apple Silicon Metal GPU.
    pub fn ask_halves(
        mut self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Vec<Vec<u16>>, Prng), ENNError> {
        if num_arms == 0 {
            return Err(ENNError::InvalidParameter(
                "num_arms must be > 0, got 0".to_string(),
            ));
        }
        let t0 = Instant::now();
        self.step = self.step.wrapping_add(1);
        let (rng, raw_seed) = rng.next_u64();
        let draw_seed = crate::semantics::random::splitmix64(
            raw_seed ^ self.step.wrapping_mul(0x9e37_79b9_7f4a_7c15),
        );
        if self.init_only || self.search.is_none() {
            return Ok(ask_warmup(self, num_arms, draw_seed, t0, rng));
        }
        if self
            .pending
            .iter()
            .any(|g| matches!(g, PendingGroup::Replace { .. }))
        {
            return Err(ENNError::InvalidParameter(
                "pending regional replacement must be completed or cancelled before proposing"
                    .into(),
            ));
        }
        if !self.restarts.is_empty() {
            return ask_restarts(self, num_arms, draw_seed, t0, rng);
        }
        let mut s = self.search.take().expect("search initialized");
        let idle_count = count_idle(&self, &s);
        if idle_count == 0 {
            self.search = Some(s);
            return Err(ENNError::InvalidParameter(
                "no eligible idle region slots available; complete or cancel pending evaluations first"
                    .into(),
            ));
        }
        let issue_n = idle_count.min(num_arms).max(1);
        let num_dim = self.domain.num_dim();
        let mut flat_rows = Vec::with_capacity(num_arms);
        let mut new_groups = Vec::with_capacity(issue_n);
        let mut total_cands = 0usize;
        for q in 0..issue_n {
            let quota = (num_arms / issue_n) + usize::from(q < (num_arms % issue_n));
            let q_seed = crate::semantics::random::splitmix64(
                draw_seed ^ ((q as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)),
            );
            let (next_s, prop, dev_rows, host_rows, count) = propose_slot(
                s,
                quota,
                q_seed,
                self.single_state,
                self.base_cands,
                self.enn_res.ask,
                num_dim,
            )?;
            s = next_s;
            total_cands += count;
            let k = host_rows.len();
            let ids: Vec<EvaluationId> = (0..k)
                .map(|_| {
                    let id = EvaluationId(self.next_id);
                    self.next_id = self.next_id.saturating_add(1);
                    id
                })
                .collect();
            flat_rows.extend(host_rows.iter().cloned());
            new_groups.push(PendingGroup::Active {
                prop: Box::new(prop),
                dev_rows,
                ids,
                halves: host_rows,
                resolved: vec![None; k],
                cancelled: vec![false; k],
            });
        }
        self.search = Some(s);
        Arc::make_mut(&mut self.pending).extend(new_groups);
        self.telemetry.num_candidates = total_cands;
        self.telemetry.dt_gen = t0.elapsed().as_secs_f64();
        Ok((self, flat_rows, rng))
    }

    pub fn ask(self, num_arms: usize, rng: Prng) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        let d = self.domain.num_dim();
        let (next, halves, rng) = self.ask_halves(num_arms, rng)?;
        let unit = decode_halves(&halves, d);
        Ok((next, unit, rng))
    }

    pub fn ask_natural(
        self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        ask_domain(self, num_arms, rng, Self::ask, |e| &e.domain)
    }
}
