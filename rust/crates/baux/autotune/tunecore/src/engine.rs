//! Linear-modal `Tunable` protocol and online `ContextTuner` backed by
//! `baux::TypedOptimizer<Minimize, ...>` (`TuRBO-ENN`).

use std::collections::HashMap;

use ndarray::Array2;

use super::surrogate::{FeasPoint, delta_res};
use super::{ab, cache, manifest};
use ab::{BenchConfig, BenchSample};
use baux::config::{OptimizerConfig, turbo_enn};
use baux::error::ENNError;
use baux::hash::AffineKey;
use baux::optimizer::BayesOptimizer;
use baux::semantics::autotune as sa;
use baux::sense::Minimize;
use baux::strategy::Strategy;
use cache::{AutotuneKey, CacheRecord, TuneCache};
use engine::typestate::{Ready, TypedOptimizer};
use engine::unified_opt::CpuBackend;

pub use baux::artifact::autotune::{AuditStats, RejectReason};

type WarmupOut<S, H> = (
    TypedOptimizer<Minimize, Ready, CpuBackend>,
    Option<Incumbent<S, H>>,
    Vec<FeasPoint>,
    usize,
    usize,
    AffineKey,
);

#[derive(Clone, Copy, Debug)]
pub(crate) enum EvalOut {
    Feasible(f64),
    Rejected(f64),
}

impl EvalOut {
    pub(crate) const fn raw(self) -> f64 {
        match self {
            Self::Feasible(v) | Self::Rejected(v) => v,
        }
    }

    pub(crate) const fn ok(self) -> Option<f64> {
        match self {
            Self::Feasible(v) => Some(v),
            Self::Rejected(_) => None,
        }
    }
}

/// Move-only linear witness proving a compiled handle passed `spill == 0 B`
/// and `fp_atomics == 0`.
#[must_use = "Audited kernel handle must be parity-verified before benchmarking"]
pub struct Audited<H> {
    handle: H,
    stats: AuditStats,
}

impl<H> Audited<H> {
    pub fn seal(handle: H, stats: AuditStats) -> Result<Self, RejectReason> {
        if stats.spill_bytes > 0 {
            return Err(RejectReason::Spill(stats.spill_bytes));
        }
        if stats.fp_atomics > 0 {
            return Err(RejectReason::Atomic(stats.fp_atomics));
        }
        Ok(Self { handle, stats })
    }
}

/// Move-only linear witness proving a handle passed `0 B` spill AND parity.
#[must_use = "Verified kernel handle must be benchmarked or promoted"]
pub struct Verified<H> {
    handle: H,
    stats: AuditStats,
}

impl<H> Verified<H> {
    pub fn inner(&self) -> &H {
        &self.handle
    }

    pub const fn stats(&self) -> AuditStats {
        self.stats
    }
}

/// Kernel or data-structure family participating in online Contextual BO.
pub trait Tunable {
    type Spec: Copy + Eq + core::fmt::Debug;
    type Handle;

    fn family(&self) -> sa::OpFamily;
    fn hw(&self) -> sa::HardwareProfile;
    fn action_dim(&self) -> usize;
    fn decode(&self, u: &[f64], ctx: sa::ShapeContext) -> Self::Spec;
    fn tag(&self, spec: Self::Spec) -> String;
    fn audit(
        &self,
        spec: Self::Spec,
        ctx: sa::ShapeContext,
    ) -> Result<(Self::Handle, AuditStats), RejectReason>;
    fn verify(&self, handle: &Self::Handle, ctx: sa::ShapeContext) -> Result<(), RejectReason>;
    fn run(&self, handle: &Self::Handle, ctx: sa::ShapeContext);

    /// Execute one timed iteration and return its duration in nanoseconds.
    /// Defaults to host wall-clock around [`Self::run`]; GPU backends override
    /// with hardware device timestamps (`GPUStartTime`/`GPUEndTime`, CUDA
    /// events) so compositor and host-wakeup jitter cannot corrupt BO.
    fn run_ns(&self, handle: &Self::Handle, ctx: sa::ShapeContext) -> f64 {
        baux::artifact::autotune::elapsed_ns(|| self.run(handle, ctx))
    }

    /// Evict caches between timed iterations so candidates are measured
    /// cold-cache like production operand streams (default: no-op).
    fn scrub(&self) {}

    /// Hardware capabilities for analytical roofline modeling (defaults to
    /// profile defaults; backends should override with queried device specs).
    fn caps(&self) -> sa::HardwareCaps {
        self.hw().caps()
    }

    /// Optional algorithmic FLOP/byte workload for roofline efficiency
    /// reporting.
    fn workload(&self, _ctx: sa::ShapeContext) -> Option<sa::OpWorkload> {
        None
    }

    /// Optional model-ranked warm-start actions injected into the initial
    /// design.
    fn priors(&self, _ctx: sa::ShapeContext) -> Vec<Vec<f64>> {
        Vec::new()
    }

    /// Optional CSP-pruned feasible candidate set (`arXiv:2509.26253`). When
    /// non-empty, `ContextTuner` optimizes directly over unvisited legal
    /// schedules.
    fn candidates(&self, _ctx: sa::ShapeContext) -> Vec<Self::Spec> {
        Vec::new()
    }

    /// Optional canonical `[0, 1]^D` encoding for `TuneCache` persistence.
    fn encode(&self, _spec: Self::Spec, _ctx: sa::ShapeContext) -> Option<Vec<f64>> {
        None
    }

    /// Optional active-subspace embedding `[0, 1]^{d_eff}` without dead axes
    /// (`arXiv:2212.11142`, `arXiv:2307.00618`).
    fn embed(&self, _spec: Self::Spec) -> Option<Vec<f64>> {
        None
    }

    /// Optional schedule-dependent analytical time in nanoseconds
    /// (`arXiv:2511.03125` $\Delta$BO baseline and `arXiv:2204.11051` $\pi$BO
    /// prior).
    fn prior_ns(&self, _spec: Self::Spec, _ctx: sa::ShapeContext) -> Option<f64> {
        None
    }
}

/// Summary returned after one deterministic tuning pass at `(ctx, hw)`.
#[derive(Clone, Debug)]
pub struct TuneReport<S> {
    pub key: AutotuneKey,
    pub winner: S,
    pub sample: BenchSample,
    pub stats: AuditStats,
    pub floor_ns: f64,
    pub eff: f64,
    pub trials: usize,
    pub promotions: usize,
    pub rejects: usize,
    pub cache_hit: bool,
}

pub(crate) struct Incumbent<S, H> {
    spec: S,
    action: Vec<f64>,
    verified: Verified<H>,
    sample: BenchSample,
    log_score: f64,
}

/// Deterministic model-guided Contextual kernel & data-structure tuner
/// driven by any BAUX [`OptimizerConfig`] + [`Strategy`] (default:
/// `TuRBO-ENN`).
pub struct ContextTuner<T: Tunable> {
    pub(crate) target: T,
    pub(crate) cache: TuneCache,
    bench: BenchConfig,
    pub(crate) domain: Vec<u8>,
    pub(crate) key: Option<AffineKey>,
    opt_cfg: OptimizerConfig,
    strategy: Strategy,
    roofline_stop: Option<f64>,
}

impl<T: Tunable> ContextTuner<T> {
    /// Construct a deterministic tuner seeded from `(hw, family, shape,
    /// domain)`.
    pub fn new(target: T, cache: TuneCache, bench: BenchConfig) -> Self {
        Self {
            target,
            cache,
            bench,
            domain: Vec::new(),
            key: None,
            opt_cfg: turbo_enn(),
            strategy: Strategy::turbo(),
            roofline_stop: None,
        }
    }

    /// Select any BAUX optimizer configuration and search strategy (e.g.,
    /// `TuRBO-ENN`, `RAASP`, `Sobol`, `Strategy::hybrid`, multi-TR).
    #[must_use]
    pub fn with_optimizer(mut self, opt_cfg: OptimizerConfig, strategy: Strategy) -> Self {
        self.opt_cfg = opt_cfg;
        self.strategy = strategy;
        self
    }

    /// Enable CubeCL-style roofline short-circuiting once incumbent efficiency
    /// reaches `target_eff` (e.g. `0.85`).
    #[must_use]
    pub fn roofline_stop(mut self, target_eff: f64) -> Self {
        self.roofline_stop = (target_eff.is_finite() && target_eff > 0.0).then_some(target_eff);
        self
    }

    /// Bind the content-addressed seed domain (e.g., code/PTX SHA-256 +
    /// device).
    pub fn with_domain(mut self, domain: impl AsRef<[u8]>) -> Self {
        self.domain = domain.as_ref().to_vec();
        self
    }

    /// Override the search key explicitly (for tests or controlled sweeps).
    pub fn with_key(mut self, key: AffineKey) -> Self {
        self.key = Some(key);
        self
    }

    pub fn cache(&self) -> &TuneCache {
        &self.cache
    }

    pub fn target(&self) -> &T {
        &self.target
    }

    fn roofline_pair(&self, ctx: sa::ShapeContext, p50_ns: f64) -> (f64, f64) {
        match self.target.workload(ctx) {
            Some(work) => {
                let caps = self.target.caps();
                (
                    sa::roofline_ns(work, caps),
                    sa::roofline_eff(work, caps, p50_ns),
                )
            }
            None => (0.0, 0.0),
        }
    }

    pub(crate) fn floor_ns(&self, ctx: sa::ShapeContext) -> f64 {
        let raw = self.roofline_pair(ctx, 1.0).0;
        if raw > 0.0 { raw.max(1.0) } else { 1.0 }
    }

    pub(crate) fn prior_log(&self, spec: T::Spec, ctx: sa::ShapeContext, floor_ns: f64) -> f64 {
        self.target
            .prior_ns(spec, ctx)
            .filter(|ns| ns.is_finite() && *ns > 0.0)
            .map_or(0.0, |ns| (ns.max(1.0) / floor_ns).ln())
    }

    pub(crate) fn should_stop(
        &self,
        ctx: sa::ShapeContext,
        inc: Option<&Incumbent<T::Spec, T::Handle>>,
    ) -> bool {
        let (Some(stop_eff), Some(cur)) = (self.roofline_stop, inc) else {
            return false;
        };
        self.roofline_pair(ctx, cur.sample.p50_ns).1 >= stop_eff
    }

    /// Resolve or tune the winning schedule for `ctx` under `budget` total
    /// TuRBO-ENN evaluations.
    pub fn tune(
        mut self,
        ctx: sa::ShapeContext,
        budget: usize,
    ) -> Result<(Self, TuneReport<T::Spec>), ENNError> {
        let key = AutotuneKey::new(self.target.hw(), self.target.family(), ctx);
        if let Some(hit) = self.cache.lookup(&key) {
            let report = self.hit_report(key, hit, ctx);
            return Ok((self, report));
        }

        let cands = self.target.candidates(ctx);
        if !cands.is_empty() {
            return self.tune_csp(key, ctx, budget, cands);
        }

        let dim = self.target.action_dim().max(1);
        let total = budget.max(4);
        let init_n = (dim + 1).clamp(3, total.min(8));
        let floor_ns = self.floor_ns(ctx);
        let k0 = self.key.take().unwrap_or_else(|| {
            manifest::seed_key(self.target.hw(), self.target.family(), ctx, &self.domain)
        });
        let mut seen: HashMap<String, EvalOut> = HashMap::new();
        let mut worst_log: Option<f64> = None;
        let (mut opt, mut inc, mut feas, mut rejects, mut trials, mut cur_key) = self
            .warmup_phase(
                ctx,
                dim,
                init_n,
                total,
                floor_ns,
                k0,
                &mut seen,
                &mut worst_log,
            )?;
        let mut promotions = 0usize;

        while trials < total && !self.should_stop(ctx, inc.as_ref()) {
            let (pending, ticket, k_mid) = opt.ask_step(1, cur_key)?;
            let action = ticket.as_array().row(0).to_vec();
            let spec = self.target.decode(&action, ctx);
            let tag = self.target.tag(spec);
            if seen.contains_key(&tag) {
                let (ready, k_next) = pending.cancel_step(ticket, k_mid)?;
                let (alt, k_alt) = self.draw_pof(ctx, dim, &feas, &seen, k_next);
                let alt_spec = self.target.decode(&alt, ctx);
                let out = self.eval_out(
                    alt_spec,
                    &alt,
                    ctx,
                    &mut inc,
                    &mut worst_log,
                    &mut promotions,
                    &mut rejects,
                    &mut seen,
                );
                feas.push(FeasPoint {
                    phi: alt,
                    feasible: out.ok().is_some(),
                });
                opt = ready;
                cur_key = k_alt;
                trials += 1;
                continue;
            }
            let out = self.eval_out(
                spec,
                &action,
                ctx,
                &mut inc,
                &mut worst_log,
                &mut promotions,
                &mut rejects,
                &mut seen,
            );
            feas.push(FeasPoint {
                phi: action,
                feasible: out.ok().is_some(),
            });
            let (ready, k_next) = if let Some(y_log) = out.ok() {
                let res = delta_res(y_log, self.prior_log(spec, ctx, floor_ns));
                pending.tell_step(ticket, &Array2::from_elem((1, 1), res).view(), k_mid)?
            } else {
                pending.cancel_step(ticket, k_mid)?
            };
            opt = ready;
            cur_key = k_next;
            trials += 1;
        }
        self.key = Some(cur_key);

        let win = inc
            .ok_or_else(|| ENNError::InvalidParameter("all autotune candidates rejected".into()))?;
        Ok(self.commit_report(key, ctx, win, trials, promotions, rejects))
    }

    fn hit_report(
        &self,
        key: AutotuneKey,
        hit: &CacheRecord,
        ctx: sa::ShapeContext,
    ) -> TuneReport<T::Spec> {
        let (floor_ns, eff) = self.roofline_pair(ctx, hit.sample.p50_ns);
        TuneReport {
            key,
            winner: self.target.decode(&hit.action, ctx),
            sample: hit.sample,
            stats: AuditStats {
                regs: hit.regs,
                smem: hit.smem,
                spill_bytes: 0,
                fp_atomics: 0,
            },
            floor_ns,
            eff,
            trials: 0,
            promotions: 0,
            rejects: 0,
            cache_hit: true,
        }
    }

    pub(crate) fn commit_report(
        mut self,
        key: AutotuneKey,
        ctx: sa::ShapeContext,
        win: Incumbent<T::Spec, T::Handle>,
        trials: usize,
        promotions: usize,
        rejects: usize,
    ) -> (Self, TuneReport<T::Spec>) {
        let stats = win.verified.stats();
        let (floor_ns, eff) = self.roofline_pair(ctx, win.sample.p50_ns);
        let tag = self.target.tag(win.spec);
        self.cache = self.cache.store(
            CacheRecord {
                key,
                shape: ctx,
                action: win.action,
                sample: win.sample,
                regs: stats.regs,
                smem: stats.smem,
            },
            &tag,
        );
        let report = TuneReport {
            key,
            winner: win.spec,
            sample: win.sample,
            stats,
            floor_ns,
            eff,
            trials,
            promotions,
            rejects,
            cache_hit: false,
        };
        (self, report)
    }

    fn seed_design(&self, ctx: sa::ShapeContext, dim: usize, x_init: &mut Array2<f64>) {
        let mut row = 0usize;
        for seed_act in self
            .cache
            .nearest_actions(self.target.hw(), self.target.family(), ctx, 2)
        {
            if row >= x_init.nrows() {
                break;
            }
            if seed_act.len() == dim {
                for j in 0..dim {
                    x_init[[row, j]] = seed_act[j];
                }
                row += 1;
            }
        }
        for prior in self.target.priors(ctx) {
            if row >= x_init.nrows() {
                break;
            }
            if prior.len() == dim {
                for j in 0..dim {
                    x_init[[row, j]] = prior[j];
                }
                row += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn warmup_phase(
        &self,
        ctx: sa::ShapeContext,
        dim: usize,
        init_n: usize,
        total: usize,
        floor_ns: f64,
        key: AffineKey,
        seen: &mut HashMap<String, EvalOut>,
        worst_log: &mut Option<f64>,
    ) -> Result<WarmupOut<T::Spec, T::Handle>, ENNError> {
        let (draw_key, k0) = key.step();
        let bounds = Array2::from_shape_fn((dim, 2), |(_, c)| if c == 0 { 0.0 } else { 1.0 });
        let (inner, _) = BayesOptimizer::new_strategy(
            bounds,
            self.opt_cfg.clone(),
            self.strategy.clone(),
            draw_key.prng(),
        )?;
        let warmup = TypedOptimizer::new(inner, Minimize);
        let (mut x_init, warmup, mut cur_key) = warmup.design_step(init_n, k0)?;
        self.seed_design(ctx, dim, &mut x_init);
        let mut ok_rows: Vec<(Vec<f64>, f64)> = Vec::with_capacity(init_n);
        let mut feas: Vec<FeasPoint> = Vec::with_capacity(init_n);
        let mut inc: Option<Incumbent<T::Spec, T::Handle>> = None;
        let mut rejects = 0usize;
        let mut trials = 0usize;
        for row in 0..init_n {
            let action = x_init.row(row).to_vec();
            let spec = self.target.decode(&action, ctx);
            let mut promo = 0usize;
            let out = self.eval_out(
                spec,
                &action,
                ctx,
                &mut inc,
                worst_log,
                &mut promo,
                &mut rejects,
                seen,
            );
            trials += 1;
            feas.push(FeasPoint {
                phi: action.clone(),
                feasible: out.ok().is_some(),
            });
            if let Some(y_log) = out.ok() {
                ok_rows.push((
                    action,
                    delta_res(y_log, self.prior_log(spec, ctx, floor_ns)),
                ));
            }
        }
        while ok_rows.is_empty() && trials < total {
            let (action, k_next) = self.draw_pof(ctx, dim, &feas, seen, cur_key);
            cur_key = k_next;
            let spec = self.target.decode(&action, ctx);
            let mut promo = 0usize;
            let out = self.eval_out(
                spec,
                &action,
                ctx,
                &mut inc,
                worst_log,
                &mut promo,
                &mut rejects,
                seen,
            );
            trials += 1;
            feas.push(FeasPoint {
                phi: action.clone(),
                feasible: out.ok().is_some(),
            });
            if let Some(y_log) = out.ok() {
                ok_rows.push((
                    action,
                    delta_res(y_log, self.prior_log(spec, ctx, floor_ns)),
                ));
            }
        }
        if ok_rows.is_empty() {
            return Err(ENNError::InvalidParameter(
                "all autotune candidates rejected".into(),
            ));
        }
        let x_ok = Array2::from_shape_fn((ok_rows.len(), dim), |(r, c)| ok_rows[r].0[c]);
        let y_ok = Array2::from_shape_fn((ok_rows.len(), 1), |(r, _)| ok_rows[r].1);
        let (ready, k2) = warmup.activate_ready(&x_ok.view(), &y_ok.view(), cur_key)?;
        Ok((ready, inc, feas, rejects, trials, k2))
    }

    pub fn eval_logs(&self, ctx: sa::ShapeContext, actions: &[Vec<f64>]) -> Vec<f64> {
        let mut inc: Option<Incumbent<T::Spec, T::Handle>> = None;
        let mut worst_log: Option<f64> = None;
        let mut promotions = 0usize;
        let mut rejects = 0usize;
        let mut seen: HashMap<String, EvalOut> = HashMap::new();
        actions
            .iter()
            .map(|action| {
                let spec = self.target.decode(action, ctx);
                self.eval_out(
                    spec,
                    action,
                    ctx,
                    &mut inc,
                    &mut worst_log,
                    &mut promotions,
                    &mut rejects,
                    &mut seen,
                )
                .raw()
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_out(
        &self,
        spec: T::Spec,
        action: &[f64],
        ctx: sa::ShapeContext,
        inc: &mut Option<Incumbent<T::Spec, T::Handle>>,
        worst_log: &mut Option<f64>,
        promotions: &mut usize,
        rejects: &mut usize,
        seen: &mut HashMap<String, EvalOut>,
    ) -> EvalOut {
        let tag = self.target.tag(spec);
        if let Some(&cached) = seen.get(&tag) {
            return cached;
        }
        let verified = match self.gate_candidate(spec, ctx) {
            Ok(v) => v,
            Err(reason) => {
                *rejects += 1;
                let pen = penalty_log(*worst_log, &reason);
                trace_record(&tag, action, "reject", pen);
                let out = EvalOut::Rejected(pen);
                seen.insert(tag, out);
                return out;
            }
        };
        if let Some(cur) = inc.as_mut() {
            if cur.spec == spec {
                let out = EvalOut::Feasible(cur.log_score);
                seen.insert(tag, out);
                return out;
            }
            let verdict = ab::compare_timed(
                self.bench,
                || self.target.scrub(),
                || self.target.run_ns(cur.verified.inner(), ctx),
                || self.target.run_ns(verified.inner(), ctx),
            );
            let ratio =
                (verdict.cand.score.max(1.0) / verdict.base.score.max(1.0)).clamp(1.0e-3, 1.0e3);
            let cand_log = cur.log_score + ratio.ln();
            *worst_log = Some(worst_log.map_or(cand_log, |w| w.max(cand_log)));
            cur.sample = verdict.base;
            if verdict.promoted {
                *cur = Incumbent {
                    spec,
                    action: action.to_vec(),
                    verified,
                    sample: verdict.cand,
                    log_score: cand_log,
                };
                *promotions += 1;
            }
            trace_record(
                &tag,
                action,
                if verdict.promoted {
                    "promoted"
                } else {
                    "measured"
                },
                cand_log,
            );
            let out = EvalOut::Feasible(cand_log);
            seen.insert(tag, out);
            out
        } else {
            let sample = ab::measure_timed(
                self.bench,
                || self.target.scrub(),
                || self.target.run_ns(verified.inner(), ctx),
            );
            let floor_ns = self.floor_ns(ctx);
            let log_score = (sample.score.max(1.0) / floor_ns).ln();
            *worst_log = Some(worst_log.map_or(log_score, |w| w.max(log_score)));
            *inc = Some(Incumbent {
                spec,
                action: action.to_vec(),
                verified,
                sample,
                log_score,
            });
            trace_record(&tag, action, "measured", log_score);
            let out = EvalOut::Feasible(log_score);
            seen.insert(tag, out);
            out
        }
    }

    fn gate_candidate(
        &self,
        spec: T::Spec,
        ctx: sa::ShapeContext,
    ) -> Result<Verified<T::Handle>, RejectReason> {
        let (handle, stats) = self.target.audit(spec, ctx)?;
        let audited = Audited::seal(handle, stats)?;
        self.target.verify(&audited.handle, ctx)?;
        Ok(Verified {
            handle: audited.handle,
            stats: audited.stats,
        })
    }
}

/// Delegate trace recording to the IO adapter (`super::trace`): the pure
/// tuner engine never touches filesystem/env directly.
fn trace_record(tag: &str, action: &[f64], outcome: &str, log_score: f64) {
    super::trace::record(tag, action, outcome, log_score);
}

pub fn penalty_log(worst_log: Option<f64>, reason: &RejectReason) -> f64 {
    let base = worst_log.unwrap_or(2.5);
    match reason {
        RejectReason::Spill(bytes) => base + 0.50 + 0.10 * (1.0 + f64::from(*bytes)).ln(),
        RejectReason::Atomic(cnt) => base + 0.80 + 0.10 * (1.0 + f64::from(*cnt)).ln(),
        RejectReason::Parity(_) => base + 1.00,
        RejectReason::Build(_) => base + 1.25,
    }
}
