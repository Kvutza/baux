//! Proposal engine and lifecycle generation methods for `BayesOptimizer`.

use std::sync::Arc;

use baux::semantics::random::{prng, sobol_base, sobol_seed};

use super::BayesOptimizer;
use crate::candidates::{CandidateSampler, SobolEngine, SobolStep};
use crate::config::{CandidateConfig, InitStrategy};
use crate::error::ENNError;
use crate::hash::Prng;

/// Encapsulated candidate proposal generator and quasi-random sampler state.
#[derive(Clone)]
pub struct ProposalEngine {
    config: Arc<CandidateConfig>,
    sobol_engine: Option<SobolEngine>,
    pub(crate) sobol_base: u64,
    pub(crate) ticket_tag: Option<[u8; 32]>,
}

impl ProposalEngine {
    pub fn new(
        num_dim: usize,
        config: CandidateConfig,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let (sobol_engine, rng) = if config.candidate_rv == CandidateSampler::Sobol {
            let (eng, rng) = SobolEngine::new(num_dim)?.scramble(rng);
            (Some(eng), rng)
        } else {
            (None, rng)
        };
        let (rng, seed_bytes) = rng.next_bytes::<8>();
        let sobol_base = sobol_base(u64::from_le_bytes(seed_bytes));
        Ok((
            Self {
                config: Arc::new(config),
                sobol_engine,
                sobol_base,
                ticket_tag: None,
            },
            rng,
        ))
    }

    pub fn config(&self) -> &CandidateConfig {
        &self.config
    }

    pub fn advance_sobol(mut self, count: usize) -> Result<(Self, Option<SobolStep>), ENNError> {
        let step = if self.config.candidate_rv == CandidateSampler::Sobol
            && let Some(eng) = self.sobol_engine.take()
        {
            let (next_eng, step) = eng.advance(count)?;
            self.sobol_engine = Some(next_eng);
            Some(step)
        } else {
            None
        };
        Ok((self, step))
    }

    pub(crate) fn sobol_ref(&self) -> Option<&SobolEngine> {
        self.sobol_engine.as_ref()
    }

    pub(crate) fn set_sobol(mut self, eng: Option<SobolEngine>) -> Self {
        self.sobol_engine = eng;
        self
    }

    pub fn sobol_base(&self) -> u64 {
        self.sobol_base
    }

    pub(crate) fn hash_state(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.sobol_base.to_le_bytes());
        match self.ticket_tag {
            Some(tag) => {
                buf.push(1);
                buf.extend_from_slice(&tag);
            }
            None => buf.push(0),
        }
        match &self.sobol_engine {
            Some(eng) => {
                buf.push(1);
                buf.extend_from_slice(&eng.consumed().to_le_bytes());
                match eng.shift() {
                    Some(shift) => {
                        buf.push(1);
                        for &v in shift {
                            buf.extend_from_slice(&v.to_bits().to_le_bytes());
                        }
                    }
                    None => buf.push(0),
                }
            }
            None => buf.push(0),
        }
    }

    pub fn reseed_sobol(
        mut self,
        generation: usize,
        obs_count: usize,
        arms: usize,
    ) -> Result<Self, ENNError> {
        let Some(engine) = self.sobol_engine.as_ref() else {
            return Ok(self);
        };
        let dimension = engine.dimension();
        let seed = sobol_seed(self.sobol_base, generation, obs_count, arms);
        let (next, _) = SobolEngine::new(dimension)?.scramble(prng(seed));
        self.sobol_engine = Some(next);
        Ok(self)
    }
}

impl BayesOptimizer {
    /// Increment restart generation.
    pub fn increment_generation(mut self) -> Self {
        self.warmup.generation += 1;
        self
    }

    /// Get restart generation.
    pub fn restart_generation(&self) -> usize {
        self.warmup.generation
    }

    pub(crate) fn reinit_left(&self) -> Option<usize> {
        self.warmup.reinit_left
    }

    pub(crate) fn init_kind(&self) -> InitStrategy {
        self.warmup.kind
    }

    pub(crate) fn consume_reinit(mut self, count: usize) -> Self {
        self.warmup = self.warmup.consume_reinit(count);
        self
    }

    pub(crate) fn restart_local(mut self) -> Result<Self, ENNError> {
        if self.regions.is_morbo() {
            return Ok(self);
        }
        self.posterior = self.posterior.clear()?;
        self.incumbent = self.incumbent.reset();
        let regions = Arc::try_unwrap(self.regions).unwrap_or_else(|arc| (*arc).clone());
        self.regions = Arc::new(regions.restart_local());
        self.warmup = self.warmup.restart_local();
        self.proposals.ticket_tag = None;
        Ok(self)
    }

    /// Get sobol seed base.
    pub fn sobol_base(&self) -> u64 {
        self.proposals.sobol_base()
    }

    /// Replace the persistent engine with the source's per-ask scrambled Sobol
    /// engine for MORBO.
    pub(crate) fn reseed_sobol(mut self, arms: usize) -> Result<Self, ENNError> {
        let generation = self.warmup.generation;
        let obs_count = self.posterior.obs_count();
        self.proposals = self.proposals.reseed_sobol(generation, obs_count, arms)?;
        Ok(self)
    }
}
