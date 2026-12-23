//! Whole-program synthesis (`Separate`, `Fuse`, `Sink`, `Auto`) for dense and
//! `mHC4` training plans.

use std::path::PathBuf;

use crate::BenchConfig;
use crate::synthesis as auto;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use ::executor::target::State;
use ::executor::target::Target;
use ::plan::plan::CompiledPlan;
use ::synth::synth;
use ::uop::uop::TileSchedule;
use baux::semantics::autotune::HardwareProfile;
use bayesop::{self as bayes_op, lower};

use super::session::{Trainer, init_dense, init_mhc};

/// Compilation and whole-program selection recipe for training plans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlanRecipe {
    Separate,
    #[default]
    Fuse,
    Sink,
    Auto,
}

impl PlanRecipe {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "separate" => Ok(Self::Separate),
            "fuse" => Ok(Self::Fuse),
            "sink" => Ok(Self::Sink),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "unsupported recipe {other:?}; expected 'separate', 'fuse', 'sink', or 'auto'"
            )),
        }
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Fuse => "fuse",
            Self::Sink => "sink",
            Self::Auto => "auto",
        }
    }

    pub const fn fixed(self) -> Option<synth::Recipe> {
        match self {
            Self::Separate => Some(synth::Recipe::Separate),
            Self::Fuse => Some(synth::Recipe::Fuse),
            Self::Sink => Some(synth::Recipe::Sink),
            Self::Auto => None,
        }
    }
}

/// Summary metadata of the active compiled training plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanStats {
    pub recipe: String,
    pub launches: usize,
    pub scratch_bytes: u64,
    pub trials: usize,
    pub duplicates: usize,
    pub hint: bool,
}

pub type PlanTuple = (String, usize, u64, usize, usize, bool);

impl PlanStats {
    pub fn fixed(recipe: synth::Recipe, plan: &CompiledPlan) -> Self {
        Self {
            recipe: String::from(recipe_tag(recipe)),
            launches: plan.steps.len(),
            scratch_bytes: plan.scratch_bytes(),
            trials: 0,
            duplicates: 0,
            hint: false,
        }
    }

    fn selected<P>(sel: &auto::Selection<P>, plan: &CompiledPlan) -> Self {
        Self {
            recipe: choice_tag(sel.winner),
            launches: plan.steps.len(),
            scratch_bytes: plan.scratch_bytes(),
            trials: sel.trials.len(),
            duplicates: sel.duplicates,
            hint: sel.hint.is_some(),
        }
    }
}

/// Convert [`PlanStats`] into a flat PyO3-friendly tuple.
pub fn plan_tuple(meta: &PlanStats) -> PlanTuple {
    (
        meta.recipe.clone(),
        meta.launches,
        meta.scratch_bytes,
        meta.trials,
        meta.duplicates,
        meta.hint,
    )
}

/// Hardware, history, and representative batch context for `PlanRecipe::Auto`.
#[derive(Clone, Debug)]
pub struct SynthCtx {
    pub hardware: HardwareProfile,
    pub device: String,
    pub history: Option<PathBuf>,
    pub budget: usize,
    pub lr: f32,
    pub elr: f32,
    pub batches: Option<[(Vec<u32>, Vec<u32>); 2]>,
}

impl SynthCtx {
    pub fn new(hardware: HardwareProfile, device: impl Into<String>) -> Self {
        Self {
            hardware,
            device: device.into(),
            history: None,
            budget: 4,
            lr: 0.0025,
            elr: 0.008,
            batches: None,
        }
    }
}

fn recipe_tag(recipe: synth::Recipe) -> &'static str {
    match recipe {
        synth::Recipe::Separate => "separate",
        synth::Recipe::Fuse => "fuse",
        synth::Recipe::Sink => "sink",
    }
}

fn choice_tag(choice: synth::Choice) -> String {
    let base = recipe_tag(choice.recipe);
    match choice.rank {
        Some(rank) => format!("{base}@r{rank}"),
        None => String::from(base),
    }
}

fn mix_step(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn synth_batch(seq: u32, vocab: u32, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let n = seq.max(1) as usize;
    let v = u64::from(vocab.max(1));
    let mut toks = Vec::with_capacity(n);
    let mut lbls = Vec::with_capacity(n);
    let mut st = seed ^ 0x517c_c1b7_2722_0a95;
    for _ in 0..n {
        st = mix_step(st);
        let t = (st % v) as u32;
        st = mix_step(st);
        let l = (st % v) as u32;
        toks.push(t);
        lbls.push(l);
    }
    (toks, lbls)
}

fn pick_batches(
    seq: u32,
    vocab: u32,
    seed: u64,
    given: &Option<[(Vec<u32>, Vec<u32>); 2]>,
) -> [(Vec<u32>, Vec<u32>); 2] {
    if let Some(pair) = given {
        return pair.clone();
    }
    [
        synth_batch(seq, vocab, seed),
        synth_batch(seq, vocab, seed.wrapping_add(1)),
    ]
}

fn auto_exp(ctx: &SynthCtx, low_prec: bool) -> auto::Experiment {
    let mut exp = auto::Experiment::new(
        synth::Policy::new(ctx.hardware),
        ctx.device.clone(),
        ctx.budget.max(1),
    );
    exp.history = ctx.history.clone();
    exp.bench = BenchConfig {
        warmup: 2,
        iters: 3,
        pairs: 3,
        rel_margin: 0.02,
        min_margin: 0.0,
        max_tail: 5.0,
        tail_weight: 0.1,
    };
    exp.tolerance = if low_prec {
        synth::Tolerance {
            absolute: 5e-3,
            relative: 5e-3,
        }
    } else {
        synth::Tolerance {
            absolute: 1e-3,
            relative: 1e-3,
        }
    };
    exp
}

/// Compile or whole-program select a dense [`bayes_op::TrainPlan`] under
/// `recipe`.
pub fn compile_dense<T: Target<Err = String>>(
    graph: &bayes_op::GraphSpec,
    cfg: bayes_op::TrainCfg,
    gsched: TileSchedule,
    seed: u64,
    recipe: PlanRecipe,
    ctx: &SynthCtx,
    factory: impl Fn() -> Result<T, String>,
) -> Result<(bayes_op::TrainPlan, PlanStats), String> {
    let src = lower::dense::train_source(graph, cfg, gsched)?;
    if let Some(fixed) = recipe.fixed() {
        let plan = src.compile(fixed)?;
        let meta = PlanStats::fixed(fixed, &plan.plan);
        return Ok((plan, meta));
    }
    let [(t0, l0), (t1, l1)] = pick_batches(cfg.seq, graph.vocab, seed, &ctx.batches);
    let dcfg = auto::DenseCfg {
        seed,
        lr: ctx.lr,
        elr: ctx.elr,
        batches: [(&t0, &l0), (&t1, &l1)],
    };
    let sel = auto_exp(ctx, cfg.gemm_dtype.is_some()).select_train(src, dcfg, factory)?;
    let meta = PlanStats::selected(&sel, &sel.model.plan);
    Ok((sel.model, meta))
}

fn head_vocab(head: bayes_op::HeadKind) -> u32 {
    match head {
        bayes_op::HeadKind::SampledSoftmax { vocab, .. }
        | bayes_op::HeadKind::ExactSoftmax { vocab }
        | bayes_op::HeadKind::UniformNegs { vocab, .. } => vocab.max(1),
        _ => 1,
    }
}

/// Compile or whole-program select a [`lower::MhcPlan`] under `recipe`.
pub fn compile_mhc<T: Target<Err = String>>(
    model: &bayes_op::ModelConfig,
    cfg: lower::MhcCfg,
    gsched: TileSchedule,
    seed: u64,
    recipe: PlanRecipe,
    ctx: &SynthCtx,
    factory: impl Fn() -> Result<T, String>,
) -> Result<(lower::MhcPlan, PlanStats), String> {
    let src = lower::mhc::mhc_source(model, cfg, gsched, lower::mhc::DEFAULT_ROLIM)?;
    if let Some(fixed) = recipe.fixed() {
        let plan = src.compile(fixed)?;
        let meta = PlanStats::fixed(fixed, &plan.plan);
        return Ok((plan, meta));
    }
    let [(t0, l0), (t1, l1)] =
        pick_batches(model.context, head_vocab(model.head), seed, &ctx.batches);
    let mcfg = auto::MhcJobCfg {
        seed,
        lr: ctx.lr,
        elr: ctx.elr,
        batches: [(&t0, &l0), (&t1, &l1)],
    };
    let sel = auto_exp(ctx, cfg.gemm_dtype.is_some()).select_mhc(src, mcfg, factory)?;
    let meta = PlanStats::selected(&sel, &sel.model.plan);
    Ok((sel.model, meta))
}

impl<T: Target<Err = String>> Trainer<T> {
    /// Build a dense trainer compiled or whole-program selected under `recipe`.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_plan(
        t_train: T,
        t_eval: T,
        gsched: TileSchedule,
        graph: bayes_op::GraphSpec,
        mut cfg: bayes_op::TrainCfg,
        seed: u64,
        recipe: PlanRecipe,
        ctx: &SynthCtx,
        factory: impl Fn() -> Result<T, String>,
    ) -> Result<Self, String> {
        cfg.embed_beta = 0.5;
        cfg.embed_ridge = 1.0e-4;
        let (tp, meta) = compile_dense(&graph, cfg, gsched, seed, recipe, ctx, factory)?;
        let ep = bayes_op::lower_eval(&graph, cfg.seq, gsched, cfg.gemm_dtype)?;
        init_dense(t_train, t_eval, graph, tp, ep, seed, meta)
    }

    /// Build an `mHC4` trainer compiled or whole-program selected under
    /// `recipe`.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_plan(
        target: T,
        gsched: TileSchedule,
        model: bayes_op::ModelConfig,
        cfg: lower::MhcCfg,
        seed: u64,
        recipe: PlanRecipe,
        ctx: &SynthCtx,
        factory: impl Fn() -> Result<T, String>,
    ) -> Result<Self, String> {
        let (mp, meta) = compile_mhc(&model, cfg, gsched, seed, recipe, ctx, factory)?;
        init_mhc(target, mp, seed, meta)
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
impl Trainer<crate::plan_metal::Metal> {
    /// Build a dense trainer, live-tuning every eligible plan kernel against
    /// `manifest` before `State::new`. `trials == 0` disables the search while
    /// still compiling the untuned plan.
    #[allow(clippy::too_many_arguments)]
    pub fn dense_tuned(
        rt: std::sync::Arc<baux::apple_gpu::Runtime>,
        t_train: crate::plan_metal::Metal,
        t_eval: crate::plan_metal::Metal,
        gsched: TileSchedule,
        graph: bayes_op::GraphSpec,
        mut cfg: bayes_op::TrainCfg,
        seed: u64,
        recipe: PlanRecipe,
        manifest: &std::path::Path,
        trials: usize,
    ) -> Result<Self, String> {
        cfg.embed_beta = 0.5;
        cfg.embed_ridge = 1.0e-4;
        let fixed = recipe.fixed().unwrap_or(synth::Recipe::Fuse);
        let mut tp = lower::dense::train_source(&graph, cfg, gsched)?.compile(fixed)?;
        let ep = bayes_op::lower_eval(&graph, cfg.seq, gsched, cfg.gemm_dtype)?;
        if trials > 0 {
            crate::plan_metal::tune_plan(rt, &tp.plan, &mut tp.specs, manifest, trials)?;
        }
        let meta = PlanStats::fixed(fixed, &tp.plan);
        init_dense(t_train, t_eval, graph, tp, ep, seed, meta)
    }

    /// Build an `mHC4` trainer, live-tuning every eligible plan kernel against
    /// `manifest` before `State::new`.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_tuned(
        rt: std::sync::Arc<baux::apple_gpu::Runtime>,
        target: crate::plan_metal::Metal,
        gsched: TileSchedule,
        model: bayes_op::ModelConfig,
        cfg: lower::MhcCfg,
        seed: u64,
        recipe: PlanRecipe,
        manifest: &std::path::Path,
        trials: usize,
    ) -> Result<Self, String> {
        let fixed = recipe.fixed().unwrap_or(synth::Recipe::Fuse);
        let mut mp = lower::mhc::mhc_source(&model, cfg, gsched, lower::mhc::DEFAULT_ROLIM)?
            .compile(fixed)?;
        if trials > 0 {
            let mut tmp = State::new(target.clone(), mp.plan.clone(), &mp.specs, Vec::new())?;
            mp.init_mhc(&mut tmp, seed, 0.0, 0.0)?;
            let n = mp.model.context.max(1) as usize;
            let toks = vec![0u32; n];
            let lbls = vec![0u32; n];
            let (_st, _loss, prof) = mp.profile_mhc(tmp, &toks, &lbls, seed.wrapping_add(1))?;
            crate::plan_metal::tune_profiled(
                rt,
                &mut mp.plan,
                &mut mp.specs,
                manifest,
                trials,
                &prof,
                6,
            )?;
        }
        let meta = PlanStats::fixed(fixed, &mp.plan);
        init_mhc(target, mp, seed, meta)
    }
}
