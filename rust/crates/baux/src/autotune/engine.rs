//! Linear-modal `Tunable` protocol and online `ContextTuner` backed by
//! `baux::TypedOptimizer<Minimize, ...>` (`TuRBO-ENN`).

use std::collections::HashMap;

use ndarray::Array2;

use super::{ab, cache, manifest};
use crate::config::{OptimizerConfig, turbo_enn};
use crate::error::ENNError;
use crate::hash::AffineKey;
use crate::optimizer::BayesOptimizer;
use crate::semantics::autotune::{
    self as sa, HardwareCaps, HardwareProfile, OpFamily, OpWorkload, ShapeContext,
};
use crate::sense::Minimize;
use crate::strategy::Strategy;
use crate::typestate::{Ready, TypedOptimizer};
use crate::unified_opt::CpuBackend;
use ab::{BenchConfig, BenchSample};
use cache::{AutotuneKey, CacheRecord, TuneCache};

/// Static resource and determinism audit collected before parity or timing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuditStats {
    pub regs: u32,
    pub smem: u32,
    pub spill_bytes: u32,
    pub fp_atomics: u32,
}

/// Hard-gate rejection cause fed back to TuRBO-ENN as a cliff penalty.
#[derive(Clone, Debug, PartialEq)]
pub enum RejectReason {
    Spill(u32),
    Atomic(u32),
    Parity(f64),
    Build(String),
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

    fn family(&self) -> OpFamily;
    fn hw(&self) -> HardwareProfile;
    fn action_dim(&self) -> usize;
    fn decode(&self, u: &[f64], ctx: ShapeContext) -> Self::Spec;
    fn tag(&self, spec: Self::Spec) -> String;
    fn audit(
        &self,
        spec: Self::Spec,
        ctx: ShapeContext,
    ) -> Result<(Self::Handle, AuditStats), RejectReason>;
    fn verify(&self, handle: &Self::Handle, ctx: ShapeContext) -> Result<(), RejectReason>;
    fn run(&self, handle: &Self::Handle, ctx: ShapeContext);

    /// Hardware capabilities for analytical roofline modeling (defaults to
    /// profile defaults; backends should override with queried device specs).
    fn caps(&self) -> HardwareCaps {
        self.hw().caps()
    }

    /// Optional algorithmic FLOP/byte workload for roofline efficiency
    /// reporting.
    fn workload(&self, _ctx: ShapeContext) -> Option<OpWorkload> {
        None
    }

    /// Optional model-ranked warm-start actions injected into the initial
    /// design.
    fn priors(&self, _ctx: ShapeContext) -> Vec<Vec<f64>> {
        Vec::new()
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

struct Incumbent<S, H> {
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
    target: T,
    cache: TuneCache,
    bench: BenchConfig,
    domain: Vec<u8>,
    key: Option<AffineKey>,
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

    fn roofline_pair(&self, ctx: ShapeContext, p50_ns: f64) -> (f64, f64) {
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

    fn floor_ns(&self, ctx: ShapeContext) -> f64 {
        let raw = self.roofline_pair(ctx, 1.0).0;
        if raw > 0.0 { raw.max(1.0) } else { 1.0 }
    }

    /// Resolve or tune the winning schedule for `ctx` under `budget` total
    /// TuRBO-ENN evaluations.
    #[must_use]
    pub fn tune(
        mut self,
        ctx: ShapeContext,
        budget: usize,
    ) -> Result<(Self, TuneReport<T::Spec>), ENNError> {
        let key = AutotuneKey::new(self.target.hw(), self.target.family(), ctx);
        if let Some(hit) = self.cache.lookup(&key) {
            let report = self.hit_report(key, hit, ctx);
            return Ok((self, report));
        }

        let dim = self.target.action_dim().max(1);
        let total = budget.max(4);
        let init_n = (dim + 1).clamp(3, total.min(8));
        let k0 = self.key.take().unwrap_or_else(|| {
            manifest::seed_key(self.target.hw(), self.target.family(), ctx, &self.domain)
        });
        let mut seen: HashMap<String, f64> = HashMap::new();
        let mut worst_log: Option<f64> = None;
        let (mut opt, mut inc, mut rejects, mut trials, mut cur_key) =
            self.warmup_phase(ctx, dim, init_n, k0, &mut seen, &mut worst_log)?;
        let mut promotions = 0usize;

        while trials < total {
            if let (Some(stop_eff), Some(cur)) = (self.roofline_stop, inc.as_ref()) {
                let (_, eff) = self.roofline_pair(ctx, cur.sample.p50_ns);
                if eff >= stop_eff {
                    break;
                }
            }
            let (pending, ticket, k_mid) = opt.ask_step(1, cur_key)?;
            let action = ticket.as_array().row(0).to_vec();
            let spec = self.target.decode(&action, ctx);
            let score = self.eval_cand(
                spec,
                &action,
                ctx,
                &mut inc,
                &mut worst_log,
                &mut promotions,
                &mut rejects,
                &mut seen,
            );
            let y = Array2::from_elem((1, 1), score);
            let (ready, k_next) = pending.tell_step(ticket, &y.view(), k_mid)?;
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
        ctx: ShapeContext,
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

    fn commit_report(
        mut self,
        key: AutotuneKey,
        ctx: ShapeContext,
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

    fn seed_design(&self, ctx: ShapeContext, dim: usize, x_init: &mut Array2<f64>) {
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

    fn warmup_phase(
        &self,
        ctx: ShapeContext,
        dim: usize,
        init_n: usize,
        key: AffineKey,
        seen: &mut HashMap<String, f64>,
        worst_log: &mut Option<f64>,
    ) -> Result<
        (
            TypedOptimizer<Minimize, Ready, CpuBackend>,
            Option<Incumbent<T::Spec, T::Handle>>,
            usize,
            usize,
            AffineKey,
        ),
        ENNError,
    > {
        let (draw_key, k0) = key.step();
        let bounds = Array2::from_shape_fn((dim, 2), |(_, c)| if c == 0 { 0.0 } else { 1.0 });
        let (inner, _) = BayesOptimizer::new_strategy(
            bounds,
            self.opt_cfg.clone(),
            self.strategy.clone(),
            draw_key.prng(),
        )?;
        let warmup = TypedOptimizer::new(inner, Minimize);
        let (mut x_init, warmup, k1) = warmup.design_step(init_n, k0)?;
        self.seed_design(ctx, dim, &mut x_init);
        let mut y_init = Array2::zeros((init_n, 1));
        let mut inc: Option<Incumbent<T::Spec, T::Handle>> = None;
        let mut rejects = 0usize;
        for row in 0..init_n {
            let action = x_init.row(row).to_vec();
            let spec = self.target.decode(&action, ctx);
            let mut promo = 0usize;
            y_init[[row, 0]] = self.eval_cand(
                spec,
                &action,
                ctx,
                &mut inc,
                worst_log,
                &mut promo,
                &mut rejects,
                seen,
            );
        }
        let (ready, k2) = warmup.activate_ready(&x_init.view(), &y_init.view(), k1)?;
        Ok((ready, inc, rejects, init_n, k2))
    }

    #[cfg(test)]
    pub(crate) fn eval_logs(&self, ctx: ShapeContext, actions: &[Vec<f64>]) -> Vec<f64> {
        let mut inc: Option<Incumbent<T::Spec, T::Handle>> = None;
        let mut worst_log: Option<f64> = None;
        let mut promotions = 0usize;
        let mut rejects = 0usize;
        let mut seen: HashMap<String, f64> = HashMap::new();
        actions
            .iter()
            .map(|action| {
                let spec = self.target.decode(action, ctx);
                self.eval_cand(
                    spec,
                    action,
                    ctx,
                    &mut inc,
                    &mut worst_log,
                    &mut promotions,
                    &mut rejects,
                    &mut seen,
                )
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_cand(
        &self,
        spec: T::Spec,
        action: &[f64],
        ctx: ShapeContext,
        inc: &mut Option<Incumbent<T::Spec, T::Handle>>,
        worst_log: &mut Option<f64>,
        promotions: &mut usize,
        rejects: &mut usize,
        seen: &mut HashMap<String, f64>,
    ) -> f64 {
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
                seen.insert(tag, pen);
                return pen;
            }
        };
        if let Some(cur) = inc.as_mut() {
            if cur.spec == spec {
                seen.insert(tag, cur.log_score);
                return cur.log_score;
            }
            let verdict = ab::compare_abba(
                self.bench,
                || self.target.run(cur.verified.inner(), ctx),
                || self.target.run(verified.inner(), ctx),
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
            seen.insert(tag, cand_log);
            cand_log
        } else {
            let sample = ab::measure_steady(self.bench, || self.target.run(verified.inner(), ctx));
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
            seen.insert(tag, log_score);
            log_score
        }
    }

    fn gate_candidate(
        &self,
        spec: T::Spec,
        ctx: ShapeContext,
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

pub(crate) fn penalty_log(worst_log: Option<f64>, reason: &RejectReason) -> f64 {
    let base = worst_log.unwrap_or(2.5);
    match reason {
        RejectReason::Spill(bytes) => base + 0.50 + 0.10 * (1.0 + f64::from(*bytes)).ln(),
        RejectReason::Atomic(cnt) => base + 0.80 + 0.10 * (1.0 + f64::from(*cnt)).ln(),
        RejectReason::Parity(_) => base + 1.00,
        RejectReason::Build(_) => base + 1.25,
    }
}
