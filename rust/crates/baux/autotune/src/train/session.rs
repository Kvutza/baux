//! Pure FBIP target-polymorphic training session (`Trainer<T>`) executing
//! unified-IR dense and `mHC4` + `PISA` plans over `State<T>` by value.

use ::executor::target::{GroupLrs, State, Target};
use ::synth::synth::Recipe;
use ::uop::uop::TileSchedule;
use baux::semantics::profile::StepProfile;
use bayesop::lower::{MhcCfg, MhcPlan, lower_mhc};
use bayesop::{
    CreditInfo, EvalPlan, GraphSpec, ModelConfig, StepGuard, TrainCfg, TrainPlan, lower_eval,
    lower_train,
};

use super::codec;
use super::slots::{self, LayoutEntry};
use super::synthesis::PlanStats;

pub type MetricsTuple = (f64, f32, u32, f64, u32);
pub type AuditTuple = (bool, usize, usize, Vec<(String, f32)>);
pub type CreditTuple = (
    String,
    Vec<(String, String)>,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
);
pub type SpanTuple = (String, u32, u32, f64, f64, u64, u64, u32, u32, u32);
pub type ProfileTuple = (String, f64, f64, u32, u32, Vec<SpanTuple>);
pub type GroupRow = (String, String, String, String, String, f32, f32);
pub type StageTuple = (Vec<GroupRow>, (f32, f32, f32), (String, f32, f32, f32));

fn post_tag(tx: bayesop::MatrixTx) -> String {
    let mut parts: Vec<&'static str> = Vec::new();
    if tx.post.ada_beta.is_some() {
        parts.push("ada_scale");
    }
    if tx.post.tangent_proj {
        parts.push("tangent_proj");
    }
    if parts.is_empty() {
        String::from("none")
    } else {
        parts.join("+")
    }
}

fn mat_row(name: &str, tx: bayesop::MatrixTx) -> GroupRow {
    (
        String::from(name),
        String::from(tx.mom.tag()),
        String::from(tx.metric.tag()),
        String::from(tx.spectral.tag()),
        post_tag(tx),
        tx.post.lr,
        tx.post.decay,
    )
}

fn prox_name(kind: Option<::belief::belief::ProxKind>) -> String {
    match kind {
        None => String::from("none"),
        Some(::belief::belief::ProxKind::Clamp) => String::from("clamp"),
        Some(::belief::belief::ProxKind::Sign) => String::from("sign"),
        Some(::belief::belief::ProxKind::Relu) => String::from("relu"),
    }
}

/// Convert a machine-computed [`CreditInfo`] into a PyO3-friendly tuple.
#[must_use]
pub fn credit_tuple(c: CreditInfo) -> CreditTuple {
    (
        String::from(c.pull.tag()),
        vec![
            (String::from("qkv"), String::from(c.qkv)),
            (String::from("out"), String::from(c.out)),
            (String::from("shared"), String::from(c.shared)),
            (String::from("router"), String::from(c.router)),
            (String::from("routed_moe"), String::from(c.routed_moe)),
            (String::from("readout"), String::from(c.readout)),
            (String::from("attention"), String::from(c.attention)),
            (String::from("swiglu"), String::from(c.swiglu)),
            (String::from("norms"), String::from(c.norms)),
            (String::from("mhc_site"), String::from(c.mhc_site)),
        ],
        c.total_params,
        c.matrix_params,
        c.zero_wt_params,
        c.zero_deriv_params,
        c.wt_gemms,
        c.deriv_kernels,
    )
}

/// Convert a [`StepProfile`] into a flat PyO3-friendly tuple.
pub fn profile_tuple(prof: StepProfile) -> ProfileTuple {
    let spans = prof
        .spans
        .into_iter()
        .map(|s| {
            (
                s.name,
                s.spec_idx,
                s.stream,
                s.start_us,
                s.dur_us,
                s.flops,
                s.min_bytes,
                s.regs,
                s.smem,
                s.spills,
            )
        })
        .collect();
    (
        prof.target,
        prof.wall_ms,
        prof.gpu_ms,
        prof.peak_gflops,
        prof.bw_gbs,
        spans,
    )
}

#[derive(Clone, Copy)]
pub struct StepMetrics {
    pub loss: f64,
    pub scale: f32,
    pub backoffs: u32,
    pub step: u32,
}

impl StepMetrics {
    #[must_use]
    pub fn with_wall(self, step_wall_ms: f64) -> MetricsTuple {
        (
            self.loss,
            self.scale,
            self.backoffs,
            step_wall_ms,
            self.step,
        )
    }
}

#[allow(clippy::large_enum_variant)]
pub enum PlanKind<T: Target<Err = String>> {
    Dense {
        graph: GraphSpec,
        tp: TrainPlan,
        ep: EvalPlan,
        est: State<T>,
    },
    Mhc {
        mp: MhcPlan,
        seed: u64,
    },
}

/// Resident unified-IR trainer parameterized over any `Target` (`Cpu`, `Metal`,
/// `Cuda`). Linearly owns `State<T>` with no uninitialized hole.
pub struct Trainer<T: Target<Err = String>> {
    kind: PlanKind<T>,
    st: State<T>,
    guard: StepGuard,
    steps: u32,
    meta: PlanStats,
}

type StepOk<T> = (State<T>, f64, u32, StepProfile);
type StepErr<T> = (Option<State<T>>, String);
type TrainErr<T> = (Option<Trainer<T>>, String);
type ProfOut<T> = (Trainer<T>, (StepMetrics, StepProfile));

#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn step_dense<T: Target<Err = String>>(
    tp: &TrainPlan,
    mut st: State<T>,
    tokens: &[u32],
    labels: &[u32],
    lrs: GroupLrs,
    next_step: u32,
    profiled: bool,
) -> Result<StepOk<T>, StepErr<T>> {
    if let Err(err) = tp
        .set_lrs(&mut st, lrs, next_step as f32)
        .and_then(|()| tp.write_batch(&mut st, tokens, labels))
        .and_then(|()| tp.rotate_kacz(&mut st, u64::from(next_step).saturating_add(1)))
    {
        return Err((Some(st), err));
    }
    let (st, prof) = if profiled {
        st.profile().map_err(|e| (None, e))?
    } else {
        (
            st.run().map_err(|e| (None, e))?,
            StepProfile::empty("none", 0.0),
        )
    };
    let seq = tp.seq as usize;
    let nll = match st.read_f32(tp.slots.nll, seq) {
        Ok(v) => v,
        Err(e) => return Err((Some(st), e)),
    };
    let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / (seq as f64);
    let bk = st
        .read_f32(tp.slots.g_bk, 1)
        .map(|v| v[0].max(0.0) as u32)
        .unwrap_or(0);
    Ok((st, mean, bk, prof))
}

#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn step_mhc<T: Target<Err = String>>(
    mp: &MhcPlan,
    seed: u64,
    mut st: State<T>,
    tokens: &[u32],
    labels: &[u32],
    lrs: GroupLrs,
    next_step: u32,
    profiled: bool,
) -> Result<StepOk<T>, StepErr<T>> {
    if let Err(err) = mp.set_lrs(&mut st, lrs) {
        return Err((Some(st), err));
    }
    let s = seed.wrapping_add(u64::from(next_step));
    let (st, mean, prof) = if profiled {
        mp.profile_mhc(st, tokens, labels, s)
            .map_err(|e| (None, e))?
    } else {
        let (st, m) = mp.step_mhc(st, tokens, labels, s).map_err(|e| (None, e))?;
        (st, m, StepProfile::empty("none", 0.0))
    };
    let bk = st
        .read_f32(mp.slots.g_bk, 1)
        .map(|v| v[0].max(0.0) as u32)
        .unwrap_or(0);
    Ok((st, mean, bk, prof))
}

#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn eval_dense<T: Target<Err = String>>(
    graph: GraphSpec,
    tp: TrainPlan,
    ep: EvalPlan,
    mut est: State<T>,
    st: State<T>,
    guard: StepGuard,
    steps: u32,
    meta: PlanStats,
    tokens: &[u32],
    labels: &[u32],
    zero: Option<&[String]>,
) -> Result<(Trainer<T>, f64), TrainErr<T>> {
    if let Err(err) = ep.sync_train(&mut est, &tp, &st) {
        let tr = Trainer {
            kind: PlanKind::Dense { graph, tp, ep, est },
            st,
            guard,
            steps,
            meta,
        };
        return Err((Some(tr), err));
    }
    for span in zero.unwrap_or(&[]) {
        if let Err(err) = slots::zero_dense(&graph, &tp, &ep, &mut est, span.as_str()) {
            let tr = Trainer {
                kind: PlanKind::Dense { graph, tp, ep, est },
                st,
                guard,
                steps,
                meta,
            };
            return Err((Some(tr), err));
        }
    }
    let (est, loss) = ep.eval_loss(est, tokens, labels).map_err(|e| (None, e))?;
    let tr = Trainer {
        kind: PlanKind::Dense { graph, tp, ep, est },
        st,
        guard,
        steps,
        meta,
    };
    Ok((tr, loss))
}

#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn eval_mhc<T: Target<Err = String>>(
    mp: MhcPlan,
    seed: u64,
    mut st: State<T>,
    guard: StepGuard,
    steps: u32,
    meta: PlanStats,
    tokens: &[u32],
    labels: &[u32],
    zero: Option<&[String]>,
) -> Result<(Trainer<T>, f64), TrainErr<T>> {
    let saved = match zero {
        Some(spans) => match slots::zero_mhc(&mp, &mut st, spans) {
            Ok(v) => v,
            Err(err) => {
                let tr = Trainer {
                    kind: PlanKind::Mhc { mp, seed },
                    st,
                    guard,
                    steps,
                    meta,
                };
                return Err((Some(tr), err));
            }
        },
        None => Vec::new(),
    };
    let (mut ns, loss) = mp
        .eval_mhc(st, tokens, labels, seed ^ 0xE7A1_0001)
        .map_err(|e| (None, e))?;
    for (id, raw) in saved.into_iter().rev() {
        if let Err(err) = ns.write_val(id, &raw) {
            let tr = Trainer {
                kind: PlanKind::Mhc { mp, seed },
                st: ns,
                guard,
                steps,
                meta,
            };
            return Err((Some(tr), err));
        }
    }
    let tr = Trainer {
        kind: PlanKind::Mhc { mp, seed },
        st: ns,
        guard,
        steps,
        meta,
    };
    Ok((tr, loss))
}

pub(super) fn init_dense<T: Target<Err = String>>(
    t_train: T,
    t_eval: T,
    graph: GraphSpec,
    tp: TrainPlan,
    ep: EvalPlan,
    seed: u64,
    meta: PlanStats,
) -> Result<Trainer<T>, String> {
    let mut st = State::new(t_train, tp.plan.clone(), &tp.specs, Vec::new())?;
    let est = State::new(t_eval, ep.plan.clone(), &ep.specs, Vec::new())?;
    tp.init_state(&mut st, seed, 0.0, 0.0)?;
    st.write_f32(tp.slots.emb_prec, &vec![0.0f32; tp.width as usize])?;
    Ok(Trainer {
        kind: PlanKind::Dense { graph, tp, ep, est },
        st,
        guard: StepGuard::new(),
        steps: 0,
        meta,
    })
}

pub(super) fn init_mhc<T: Target<Err = String>>(
    target: T,
    mp: MhcPlan,
    seed: u64,
    meta: PlanStats,
) -> Result<Trainer<T>, String> {
    let mut st = State::new(target, mp.plan.clone(), &mp.specs, Vec::new())?;
    mp.init_mhc(&mut st, seed, 0.0, 0.0)?;
    Ok(Trainer {
        kind: PlanKind::Mhc { mp, seed },
        st,
        guard: StepGuard::new(),
        steps: 0,
        meta,
    })
}

impl<T: Target<Err = String>> Trainer<T> {
    pub fn build_dense(
        t_train: T,
        t_eval: T,
        gsched: TileSchedule,
        graph: GraphSpec,
        mut cfg: TrainCfg,
        seed: u64,
    ) -> Result<Self, String> {
        cfg.embed_beta = 0.5;
        cfg.embed_ridge = 1.0e-4;
        let tp = lower_train(&graph, cfg, gsched)?;
        let ep = lower_eval(&graph, cfg.seq, gsched, cfg.gemm_dtype)?;
        let meta = PlanStats::fixed(Recipe::Fuse, &tp.plan);
        init_dense(t_train, t_eval, graph, tp, ep, seed, meta)
    }

    pub fn build_mhc(
        target: T,
        gsched: TileSchedule,
        model: ModelConfig,
        cfg: MhcCfg,
        seed: u64,
    ) -> Result<Self, String> {
        let mp = lower_mhc(&model, cfg, gsched)?;
        let meta = PlanStats::fixed(Recipe::Fuse, &mp.plan);
        init_mhc(target, mp, seed, meta)
    }

    pub fn plan_stats(&self) -> &PlanStats {
        &self.meta
    }

    pub fn seq_len(&self) -> usize {
        match &self.kind {
            PlanKind::Dense { tp, .. } => tp.seq as usize,
            PlanKind::Mhc { mp, .. } => mp.model.context as usize,
        }
    }

    pub fn vocab_size(&self) -> u32 {
        match &self.kind {
            PlanKind::Dense { tp, .. } => tp.vocab,
            PlanKind::Mhc { mp, .. } => mp.slots.short.vocab,
        }
    }

    pub fn width(&self) -> u32 {
        match &self.kind {
            PlanKind::Dense { tp, .. } => tp.width,
            PlanKind::Mhc { mp, .. } => mp.model.d_model,
        }
    }

    pub fn step_count(&self) -> u32 {
        self.steps
    }

    pub fn check_batch(&self, tokens: &[u32], labels: &[u32]) -> Result<(), String> {
        let seq = self.seq_len();
        if tokens.len() != seq {
            return Err(format!(
                "tokens length {} does not match seq_len {seq}",
                tokens.len()
            ));
        }
        if labels.len() != seq {
            return Err(format!(
                "labels length {} does not match seq_len {seq}",
                labels.len()
            ));
        }
        let v = self.vocab_size();
        if let Some(&bad) = tokens.iter().find(|&&t| t >= v) {
            return Err(format!("token id {bad} out of range for vocab {v}"));
        }
        if let Some(&bad) = labels.iter().find(|&&t| t >= v) {
            return Err(format!("label id {bad} out of range for vocab {v}"));
        }
        Ok(())
    }

    #[allow(clippy::result_large_err)]
    pub fn step_lrs(
        self,
        tokens: &[u32],
        labels: &[u32],
        lrs: GroupLrs,
        eta: f32,
    ) -> Result<(Self, StepMetrics), TrainErr<T>> {
        if let Err(err) = self.check_batch(tokens, labels) {
            return Err((Some(self), err));
        }
        let Self {
            kind,
            st,
            guard,
            steps,
            meta,
        } = self;
        let next_step = steps + 1;
        let eff = lrs.scale(eta.max(0.0));
        let res = match &kind {
            PlanKind::Dense { tp, .. } => step_dense(tp, st, tokens, labels, eff, next_step, false),
            PlanKind::Mhc { mp, seed } => {
                step_mhc(mp, *seed, st, tokens, labels, eff, next_step, false)
            }
        };
        let (st, loss, dev_bk, _) = match res {
            Ok(out) => out,
            Err((Some(st), err)) => {
                return Err((
                    Some(Self {
                        kind,
                        st,
                        guard,
                        steps,
                        meta,
                    }),
                    err,
                ));
            }
            Err((None, err)) => return Err((None, err)),
        };
        let (guard, scale) = guard.observe(loss);
        let metrics = StepMetrics {
            loss,
            scale,
            backoffs: guard.backoffs.max(dev_bk),
            step: next_step,
        };
        Ok((
            Self {
                kind,
                st,
                guard,
                steps: next_step,
                meta,
            },
            metrics,
        ))
    }

    #[allow(clippy::result_large_err)]
    pub fn step_run(
        self,
        tokens: &[u32],
        labels: &[u32],
        lr: f32,
        elr: f32,
        eta: f32,
    ) -> Result<(Self, StepMetrics), TrainErr<T>> {
        self.step_lrs(tokens, labels, GroupLrs::from_pair(lr, elr), eta)
    }

    #[allow(clippy::result_large_err)]
    pub fn profile_lrs(
        self,
        tokens: &[u32],
        labels: &[u32],
        lrs: GroupLrs,
        eta: f32,
    ) -> Result<ProfOut<T>, TrainErr<T>> {
        if let Err(err) = self.check_batch(tokens, labels) {
            return Err((Some(self), err));
        }
        let Self {
            kind,
            st,
            guard,
            steps,
            meta,
        } = self;
        let next_step = steps + 1;
        let eff = lrs.scale(eta.max(0.0));
        let res = match &kind {
            PlanKind::Dense { tp, .. } => step_dense(tp, st, tokens, labels, eff, next_step, true),
            PlanKind::Mhc { mp, seed } => {
                step_mhc(mp, *seed, st, tokens, labels, eff, next_step, true)
            }
        };
        let (st, loss, dev_bk, prof) = match res {
            Ok(out) => out,
            Err((Some(st), err)) => {
                return Err((
                    Some(Self {
                        kind,
                        st,
                        guard,
                        steps,
                        meta,
                    }),
                    err,
                ));
            }
            Err((None, err)) => return Err((None, err)),
        };
        let (guard, scale) = guard.observe(loss);
        let metrics = StepMetrics {
            loss,
            scale,
            backoffs: guard.backoffs.max(dev_bk),
            step: next_step,
        };
        Ok((
            Self {
                kind,
                st,
                guard,
                steps: next_step,
                meta,
            },
            (metrics, prof),
        ))
    }

    #[allow(clippy::result_large_err)]
    pub fn profile_step(
        self,
        tokens: &[u32],
        labels: &[u32],
        lr: f32,
        elr: f32,
        eta: f32,
    ) -> Result<ProfOut<T>, TrainErr<T>> {
        self.profile_lrs(tokens, labels, GroupLrs::from_pair(lr, elr), eta)
    }

    #[allow(clippy::result_large_err)]
    pub fn eval_nll(
        self,
        tokens: &[u32],
        labels: &[u32],
        zero: Option<&[String]>,
    ) -> Result<(Self, f64), TrainErr<T>> {
        if let Err(err) = self.check_batch(tokens, labels) {
            return Err((Some(self), err));
        }
        let Self {
            kind,
            st,
            guard,
            steps,
            meta,
        } = self;
        match kind {
            PlanKind::Dense { graph, tp, ep, est } => eval_dense(
                graph, tp, ep, est, st, guard, steps, meta, tokens, labels, zero,
            ),
            PlanKind::Mhc { mp, seed } => {
                eval_mhc(mp, seed, st, guard, steps, meta, tokens, labels, zero)
            }
        }
    }

    pub fn inventory(&self) -> Vec<(String, Vec<usize>)> {
        slots::inventory(&self.kind)
    }

    pub fn layout(&self) -> Vec<LayoutEntry> {
        slots::layout(&self.kind)
    }

    pub fn param_count(&self) -> usize {
        slots::param_count(&self.kind)
    }

    pub fn group_policy(&self) -> [&'static str; 4] {
        match &self.kind {
            PlanKind::Dense { tp, .. } => tp.groups.tags(),
            PlanKind::Mhc { mp, .. } => mp.groups.tags(),
        }
    }

    pub fn stage_policy(&self) -> StageTuple {
        match &self.kind {
            PlanKind::Dense { tp, .. } => {
                let c = &tp.cfg;
                let tr = c
                    .opt_spec()
                    .resolve_tx(1, tp.width, c.opt_spec().default_mnd());
                let (elr, nlr) = c.plan.map_or((0.008, 0.008), |p| {
                    (p.groups.embed_ctrl.lr, p.groups.norm_ctrl.lr)
                });
                let rows = vec![
                    mat_row("trunk", tr),
                    (
                        String::from("embed"),
                        String::from("momentum"),
                        String::from("identity"),
                        String::from(bayesop::lower::update::embed_tag(tp.groups.embed)),
                        String::from("none"),
                        elr,
                        c.emb_decay(),
                    ),
                    (
                        String::from("norms"),
                        String::from("momentum"),
                        String::from("identity"),
                        String::from(bayesop::lower::update::norm_tag(tp.groups.norm)),
                        String::from("none"),
                        nlr,
                        c.norm_decay,
                    ),
                ];
                let guard = (c.guard_beta, c.guard_spike, c.guard_floor);
                let prox = (String::from("none"), 0.0, 0.0, 0.0);
                (rows, guard, prox)
            }
            PlanKind::Mhc { mp, .. } => {
                let c = &mp.cfg;
                let tr = c
                    .opt_spec()
                    .resolve_tx(1, mp.model.d_model, c.opt_spec().default_mnd());
                let exp_spec = c.expert_optspec().unwrap_or_else(|_| c.opt_spec());
                let ex = exp_spec.resolve_tx(
                    mp.model.experts.max(1),
                    mp.model.d_model,
                    exp_spec.default_mnd(),
                );
                let (elr, nlr) = c.plan.map_or((0.008, 0.008), |p| {
                    (p.groups.embed_ctrl.lr, p.groups.norm_ctrl.lr)
                });
                let rows = vec![
                    mat_row("trunk", tr),
                    mat_row("experts", ex),
                    (
                        String::from("embed"),
                        String::from("momentum"),
                        String::from("identity"),
                        String::from(bayesop::lower::update::embed_tag(mp.groups.embed)),
                        String::from("none"),
                        elr,
                        c.emb_decay(),
                    ),
                    (
                        String::from("norms"),
                        String::from("momentum"),
                        String::from("identity"),
                        String::from(bayesop::lower::update::norm_tag(mp.groups.norm)),
                        String::from("none"),
                        nlr,
                        c.norm_decay,
                    ),
                ];
                let guard = (c.guard_beta, c.guard_spike, c.guard_floor);
                let prox = (prox_name(c.prox), c.prox_gamma, c.prox_gp, c.prox_tau);
                (rows, guard, prox)
            }
        }
    }

    pub fn credit_policy(&self) -> CreditInfo {
        match &self.kind {
            PlanKind::Dense { tp, .. } => tp.credit,
            PlanKind::Mhc { mp, .. } => mp.credit,
        }
    }

    pub fn audit(&self) -> Result<AuditTuple, String> {
        codec::audit_state(&self.kind, &self.st)
    }

    pub fn digest(&self) -> Result<String, String> {
        codec::digest_state(&self.kind, &self.st)
    }

    pub fn export_bytes(&self) -> Result<Vec<u8>, String> {
        codec::export_state(
            &self.kind,
            &self.st,
            self.vocab_size(),
            self.width(),
            self.steps,
            self.guard,
        )
    }

    #[allow(clippy::result_large_err)]
    pub fn import_bytes(mut self, blob: &[u8]) -> Result<Self, (Self, String)> {
        match codec::import_state(
            &self.kind,
            &mut self.st,
            &mut self.steps,
            &mut self.guard,
            blob,
        ) {
            Ok(()) => Ok(self),
            Err(err) => Err((self, err)),
        }
    }
}
