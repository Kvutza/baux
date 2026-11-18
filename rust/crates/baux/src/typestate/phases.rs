//! Phase-specific transitions for `TypedOptimizer` (`Warmup`, `Active`,
//! `Ready`, `Pending`).

use core::marker::PhantomData;

use ndarray::{Array2, ArrayView2};

use crate::config::{ObjectivePolicy, OptimizerConfig, OptimizerSpec};
use crate::coordinate::DomainFrame;
use crate::error::ENNError;
use crate::hash::{AffineKey, Prng};
use crate::optimizer::{BayesOptimizer, EvaluationId};
use crate::sense::ObjectiveSense;
use crate::ticket::ProposalTicket;
use crate::unified_opt::{CpuBackend, OptBackend, UnifiedEngine};

use super::{Active, AskOutcome, Pending, Ready, TypedOptimizer, Warmup};

impl<O: ObjectiveSense> TypedOptimizer<O, Warmup, CpuBackend> {
    pub fn new(inner: BayesOptimizer, sense: O) -> Self {
        Self::from_engine(UnifiedEngine::from_cpu(inner), sense, CpuBackend)
    }
}

impl<O: ObjectiveSense, B: OptBackend> TypedOptimizer<O, Warmup, B> {
    pub fn from_engine(engine: UnifiedEngine, sense: O, backend: B) -> Self {
        Self {
            engine,
            sense,
            backend,
            phase: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_spec(
        domain: DomainFrame,
        config: OptimizerConfig,
        spec: &OptimizerSpec,
        policy: Option<ObjectivePolicy>,
        num_init: usize,
        sense: O,
        backend: B,
        key: AffineKey,
    ) -> Result<(Self, AffineKey), ENNError> {
        let (draw_key, next_key) = key.step();
        let engine = backend.from_spec(domain, config, spec, policy, num_init, draw_key)?;
        Ok((Self::from_engine(engine, sense, backend), next_key))
    }

    /// Pure functional warm-up design step consuming `self` and an
    /// [`AffineKey`] and returning `(design_points, next_opt, next_key)`.
    pub fn design_step(
        mut self,
        num_arms: usize,
        key: AffineKey,
    ) -> Result<(Array2<f64>, Self, AffineKey), ENNError> {
        let (draw_key, next_key) = key.step();
        let (next, x, _) = self.engine.ask_natural(num_arms, draw_key.prng())?;
        self.engine = next;
        Ok((x, self, next_key))
    }

    /// Pure functional warm-up activation consuming `self` and an [`AffineKey`]
    /// and transitioning to [`TypedOptimizer<O, Active, B>`].
    pub fn activate_step(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        key: AffineKey,
    ) -> Result<(TypedOptimizer<O, Active, B>, AffineKey), ENNError> {
        let (draw_key, next_key) = key.step();
        let y_canon = self.canonicalize_y(y);
        let (engine, _) = self
            .engine
            .tell_natural(x, &y_canon.view(), None, draw_key.prng())?;
        self.engine = engine;
        Ok((
            TypedOptimizer {
                engine: self.engine,
                sense: self.sense,
                backend: self.backend,
                phase: PhantomData,
            },
            next_key,
        ))
    }

    /// Pure functional warm-up activation transitioning directly into
    /// [`TypedOptimizer<O, Ready, B>`] for `ask_step` / `scan_step` /
    /// `pmap_branches`.
    pub fn activate_ready(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        key: AffineKey,
    ) -> Result<(TypedOptimizer<O, Ready, B>, AffineKey), ENNError> {
        let (active, next_key) = self.activate_step(x, y, key)?;
        Ok((active.into_ready(), next_key))
    }
}

impl<O: ObjectiveSense, B: OptBackend> TypedOptimizer<O, Active, B> {
    /// Propose an affine [`ProposalTicket`] in the active search phase.
    /// Consumes `self`.
    pub fn ask_ticket(
        mut self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(ProposalTicket, Self, Prng), ENNError> {
        let (ticket, next, rng) = self.engine.ask_ticket(num_arms, rng)?;
        self.engine = next;
        Ok((ticket, self, rng))
    }

    /// Consume an affine [`ProposalTicket`] and record observations under sense
    /// `O`. Consumes `self`.
    pub fn tell_ticket(
        mut self,
        ticket: ProposalTicket,
        y: &ArrayView2<f64>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let y_canon = self.canonicalize_y(y);
        let (engine, rng) = self
            .engine
            .tell_ticket(ticket, &y_canon.view(), None, rng)?;
        self.engine = engine;
        Ok((self, rng))
    }

    /// Retire an affine [`ProposalTicket`] without controller penalty under
    /// sense `O`. Consumes `self`.
    pub fn cancel_ticket(
        mut self,
        ticket: ProposalTicket,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let (engine, rng) = self.engine.cancel_ticket(ticket, rng)?;
        self.engine = engine;
        Ok((self, rng))
    }

    /// Propose candidate points in natural coordinates with consumed `self`.
    pub fn ask_natural(
        mut self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Array2<f64>, Self, Prng), ENNError> {
        let (next, x, rng) = self.engine.ask_natural(num_arms, rng)?;
        self.engine = next;
        Ok((x, self, rng))
    }

    /// Ingest observations in natural coordinates with consumed `self`.
    pub fn tell_natural(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let y_canon = self.canonicalize_y(y);
        let (engine, rng) = self.engine.tell_natural(x, &y_canon.view(), yvar, rng)?;
        self.engine = engine;
        Ok((self, rng))
    }

    /// Propose candidate points in unit coordinates with consumed `self`.
    pub fn ask(
        mut self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Array2<f64>, Self, Prng), ENNError> {
        let (next, x, rng) = self.engine.ask(num_arms, rng)?;
        self.engine = next;
        Ok((x, self, rng))
    }

    /// Ingest observations in unit coordinates with consumed `self`.
    pub fn tell(
        mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let y_canon = self.canonicalize_y(y);
        let (engine, rng) = self.engine.tell(x, &y_canon.view(), yvar, rng)?;
        self.engine = engine;
        Ok((self, rng))
    }

    /// Complete a subset of pending regional evaluations by identity under
    /// sense `O`.
    pub fn complete_ids(
        mut self,
        ids: &[EvaluationId],
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        let y_canon = self.canonicalize_y(y);
        let (engine, rng) = self.engine.complete_ids(ids, &y_canon.view(), yvar, rng)?;
        self.engine = engine;
        Ok((self, rng))
    }

    /// Retire unevaluated pending regional rows without controller penalty.
    pub fn cancel_ids(mut self, ids: &[EvaluationId], rng: Prng) -> Result<(Self, Prng), ENNError> {
        let (engine, rng) = self.engine.cancel_ids(ids, rng)?;
        self.engine = engine;
        Ok((self, rng))
    }

    /// Pure functional candidate proposal: forks `self` and returns `(next,
    /// ticket)`.
    pub fn ask_pure(
        &self,
        num_arms: usize,
        key: crate::hash::Key,
    ) -> Result<(Self, ProposalTicket), ENNError> {
        let next = self.fork()?;
        let (ticket, next, _) = next.ask_ticket(num_arms, key.prng())?;
        Ok((next, ticket))
    }

    /// Pure functional observation update: forks `self`, consumes `ticket`, and
    /// returns `next`.
    pub fn tell_pure(
        &self,
        ticket: ProposalTicket,
        y: &ArrayView2<f64>,
        key: crate::hash::Key,
    ) -> Result<Self, ENNError> {
        let next = self.fork()?;
        let (next, _) = next.tell_ticket(ticket, y, key.prng())?;
        Ok(next)
    }

    /// Enter the strict alternating [`Ready`] / [`Pending`] affine typestate
    /// protocol.
    pub fn into_ready(self) -> TypedOptimizer<O, Ready, B> {
        TypedOptimizer {
            engine: self.engine,
            sense: self.sense,
            backend: self.backend,
            phase: PhantomData,
        }
    }
}

impl<O: ObjectiveSense, B: OptBackend> TypedOptimizer<O, Ready, B> {
    /// Issue an affine [`ProposalTicket`], advance [`AffineKey`], and
    /// transition to [`TypedOptimizer<O, Pending, B>`]. Consumes `self` and
    /// `key` by value.
    pub fn ask_step(
        mut self,
        num_arms: usize,
        key: AffineKey,
    ) -> Result<AskOutcome<O, B>, ENNError> {
        let (draw_key, next_key) = key.step();
        let (ticket, next, _) = self.engine.ask_ticket(num_arms, draw_key.prng())?;
        self.engine = next;
        let pending = TypedOptimizer {
            engine: self.engine,
            sense: self.sense,
            backend: self.backend,
            phase: PhantomData,
        };
        Ok((pending, ticket, next_key))
    }
}

impl<O: ObjectiveSense, B: OptBackend> TypedOptimizer<O, Pending, B> {
    /// Consume an affine [`ProposalTicket`] and [`AffineKey`], record
    /// observations, and return to [`TypedOptimizer<O, Ready, B>`]. Consumes
    /// `self` by value.
    pub fn tell_step(
        mut self,
        ticket: ProposalTicket,
        y: &ArrayView2<f64>,
        key: AffineKey,
    ) -> Result<(TypedOptimizer<O, Ready, B>, AffineKey), ENNError> {
        let (draw_key, next_key) = key.step();
        let y_canon = self.canonicalize_y(y);
        let (engine, _) =
            self.engine
                .tell_ticket(ticket, &y_canon.view(), None, draw_key.prng())?;
        self.engine = engine;
        let ready = TypedOptimizer {
            engine: self.engine,
            sense: self.sense,
            backend: self.backend,
            phase: PhantomData,
        };
        Ok((ready, next_key))
    }

    /// Retire an affine [`ProposalTicket`] without controller penalty and
    /// return to [`TypedOptimizer<O, Ready, B>`]. Consumes `self` by value.
    pub fn cancel_step(
        mut self,
        ticket: ProposalTicket,
        key: AffineKey,
    ) -> Result<(TypedOptimizer<O, Ready, B>, AffineKey), ENNError> {
        let (draw_key, next_key) = key.step();
        let (engine, _) = self.engine.cancel_ticket(ticket, draw_key.prng())?;
        self.engine = engine;
        let ready = TypedOptimizer {
            engine: self.engine,
            sense: self.sense,
            backend: self.backend,
            phase: PhantomData,
        };
        Ok((ready, next_key))
    }
}
