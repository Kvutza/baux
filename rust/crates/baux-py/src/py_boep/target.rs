//! Multi-target `ArenaBox` dispatch (`Cpu`, `Metal`, `Cuda`) implementing
//! `baux::train::ExecArena`.

use std::path::PathBuf;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::sync::Arc;

#[cfg(all(target_os = "macos", feature = "metal"))]
use autotune::Metal;
use autotune::train::{
    AuditTuple, ExecArena, LayoutEntry, PlanRecipe, PlanStats, StepMetrics, SynthCtx, Trainer,
};
use baux::semantics::autotune::HardwareProfile;
use baux::semantics::bayes_op::{GraphSpec, ModelConfig};
use baux::semantics::profile::StepProfile;
use bayesop::TrainCfg;
use bayesop::lower::MhcCfg;
use executor::target::Cpu;
use uop::uop::TileSchedule;

use super::parse::ExecDev;

pub(super) struct BuildOpts {
    pub dev: ExecDev,
    pub recipe: PlanRecipe,
    pub history: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
    pub lr: f32,
    pub elr: f32,
    pub batches: Option<[(Vec<u32>, Vec<u32>); 2]>,
}

impl BuildOpts {
    pub(super) fn from_opt(
        dev: ExecDev,
        recipe: PlanRecipe,
        history: Option<PathBuf>,
        manifest: Option<PathBuf>,
    ) -> Self {
        Self {
            dev,
            recipe,
            history,
            manifest,
            lr: 0.0025,
            elr: 0.008,
            batches: None,
        }
    }
}

#[cfg(target_arch = "aarch64")]
const CPU_HW: HardwareProfile = HardwareProfile::CpuNeon;
#[cfg(not(target_arch = "aarch64"))]
const CPU_HW: HardwareProfile = HardwareProfile::CpuAvx512;

fn synth_ctx(hw: HardwareProfile, device: String, opts: &BuildOpts) -> SynthCtx {
    let mut ctx = SynthCtx::new(hw, device);
    ctx.history = opts.history.clone().or_else(|| {
        if let Some(env_path) = std::env::var_os("BAUX_SYNTH_HISTORY")
            && !env_path.is_empty()
        {
            return Some(PathBuf::from(env_path));
        }
        if let Some(ws) = std::env::var_os("BAUX_WORKSPACE")
            && !ws.is_empty()
        {
            return Some(PathBuf::from(ws).join(".cache/baux/synthesis.jsonl"));
        }
        Some(PathBuf::from(".cache/baux/synthesis.jsonl"))
    });
    ctx.lr = opts.lr;
    ctx.elr = opts.elr;
    ctx.batches = opts.batches.clone();
    ctx
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_ctx(m: &Metal, opts: &BuildOpts) -> SynthCtx {
    let name = m.runtime().info().name.clone();
    synth_ctx(HardwareProfile::Metal4, name, opts)
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
pub(super) struct SendCuda(Box<Trainer<cuda::tile_exec::Cuda>>);

// SAFETY: `SendCuda` is accessed exclusively through linear
// `Mutex<Option<...>>` ownership or single-owner worker handoff in `PyPending`,
// and every CUDA driver entry point in `cuda::tile_exec` binds its owning
// `CudaContext` to the calling thread before touching `CUmodule`, `CUfunction`,
// or `CUgraph`.
#[cfg(all(target_os = "linux", feature = "cuda"))]
unsafe impl Send for SendCuda {}

#[cfg(all(target_os = "linux", feature = "cuda"))]
impl core::ops::Deref for SendCuda {
    type Target = Trainer<cuda::tile_exec::Cuda>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn cuda_sched() -> TileSchedule {
    TileSchedule {
        bm: 128,
        bn: 128,
        bk: 64,
        swizzle_log: 2,
        load_latency: 4,
        ..TileSchedule::default()
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
struct CudaHandle {
    ctx: Arc<cuda::CudaContext>,
    stream: Arc<cuda::CudaStream>,
    ver: cuda::tile_exec::TileIrVersion,
    hw: HardwareProfile,
    name: String,
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
impl CudaHandle {
    fn open() -> Result<Self, String> {
        let ctx = cuda::CudaContext::new(0).map_err(|e| format!("CUDA context init: {e:?}"))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| format!("CUDA stream init: {e:?}"))?;
        let (maj, min) = ctx
            .compute_capability()
            .map_err(|e| format!("CUDA compute capability: {e:?}"))?;
        let avail = cuda::tile_exec::probe_tileiras()
            .ok_or_else(|| String::from("tileiras not found (CUDA 13.2/13.3+ required)"))?;
        let ver = cuda::tile_exec::pick_version(maj as u32, min as u32, &avail)
            .ok_or_else(|| format!("no TileIR version for sm_{maj}{min} in {avail:?}"))?;
        let hw = match maj {
            10.. => HardwareProfile::CudaSm100a,
            9 => HardwareProfile::CudaSm90a,
            _ => HardwareProfile::CudaSm80,
        };
        Ok(Self {
            ctx,
            stream,
            ver,
            hw,
            name: format!("cuda-sm{maj}{min}"),
        })
    }

    fn target(&self) -> cuda::tile_exec::Cuda {
        cuda::tile_exec::Cuda::new(Arc::clone(&self.ctx), Arc::clone(&self.stream), self.ver)
    }
}

pub(super) enum ArenaBox {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal(Box<Trainer<Metal>>),
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    Cuda(SendCuda),
    Cpu(Box<Trainer<Cpu>>),
}

macro_rules! arena_dev {
    (
        $dev:expr,cpu =>
        $cpu:expr,metal($m:ident, $ms:ident) =>
        $metal:expr,cuda($ch:ident, $cs:ident) =>
        $cuda:expr $(,)?
    ) => {
        match $dev {
            ExecDev::Cpu => Ok(Self::Cpu(Box::new($cpu?))),
            ExecDev::Metal => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    let $m = Metal::shared()?;
                    let $ms = TileSchedule::metal4_tops(32, 32, 4, false);
                    let tr = metal::objc::rc::autoreleasepool(|| $metal)?;
                    Ok(Self::Metal(Box::new(tr)))
                }
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                Err(String::from("device='metal' requires macOS with Metal 4"))
            }
            ExecDev::Cuda => {
                #[cfg(all(target_os = "linux", feature = "cuda"))]
                {
                    let $ch = CudaHandle::open()?;
                    let $cs = cuda_sched();
                    Ok(Self::Cuda(SendCuda(Box::new($cuda?))))
                }
                #[cfg(not(all(target_os = "linux", feature = "cuda")))]
                Err(String::from(
                    "device='cuda' requires Linux with CUDA Tile IR",
                ))
            }
            ExecDev::Auto => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    if let Ok($m) = Metal::shared() {
                        let $ms = TileSchedule::metal4_tops(32, 32, 4, false);
                        let tr = metal::objc::rc::autoreleasepool(|| $metal)?;
                        return Ok(Self::Metal(Box::new(tr)));
                    }
                }
                #[cfg(all(target_os = "linux", feature = "cuda"))]
                {
                    if let Ok($ch) = CudaHandle::open() {
                        let $cs = cuda_sched();
                        return Ok(Self::Cuda(SendCuda(Box::new($cuda?))));
                    }
                }
                Ok(Self::Cpu(Box::new($cpu?)))
            }
        }
    };
}

macro_rules! dispatch_arena {
    ($self:expr, | $tr:ident | $body:expr) => {
        match $self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal($tr) => $body,
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda($tr) => $body,
            Self::Cpu($tr) => $body,
        }
    };
}

macro_rules! map_arena {
    ($self:expr, | $tr:ident | $body:expr) => {
        match $self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal($tr) => {
                let $tr = *$tr;
                match metal::objc::rc::autoreleasepool(|| $body) {
                    Ok((next, out)) => Ok((Self::Metal(Box::new(next)), out)),
                    Err((maybe, err)) => Err((maybe.map(|n| Self::Metal(Box::new(n))), err)),
                }
            }
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(SendCuda($tr)) => {
                let $tr = *$tr;
                match $body {
                    Ok((next, out)) => Ok((Self::Cuda(SendCuda(Box::new(next))), out)),
                    Err((maybe, err)) => {
                        Err((maybe.map(|n| Self::Cuda(SendCuda(Box::new(n)))), err))
                    }
                }
            }
            Self::Cpu($tr) => {
                let $tr = *$tr;
                match $body {
                    Ok((next, out)) => Ok((Self::Cpu(Box::new(next)), out)),
                    Err((maybe, err)) => Err((maybe.map(|n| Self::Cpu(Box::new(n))), err)),
                }
            }
        }
    };
}

impl ArenaBox {
    pub(super) fn build_dense(
        graph: GraphSpec,
        cfg: TrainCfg,
        seed: u64,
        opts: BuildOpts,
    ) -> Result<Self, String> {
        arena_dev!(
            opts.dev,
            cpu => {
                let ctx = synth_ctx(CPU_HW, String::from("cpu"), &opts);
                Trainer::dense_plan(
                    Cpu, Cpu, TileSchedule::default(), graph, cfg, seed, opts.recipe, &ctx,
                    || Ok(Cpu),
                )
            },
            metal(m, ms) => {
                let ctx = metal_ctx(&m, &opts);
                let fm = m.clone();
                Trainer::dense_plan(
                    m.clone(), m, ms, graph, cfg, seed, opts.recipe, &ctx,
                    move || Ok(fm.clone()),
                )
            },
            cuda(ch, cs) => {
                let ctx = synth_ctx(ch.hw, ch.name.clone(), &opts);
                Trainer::dense_plan(
                    ch.target(), ch.target(), cs, graph, cfg, seed, opts.recipe, &ctx,
                    || Ok(ch.target()),
                )
            },
        )
    }

    pub(super) fn build_mhc(
        model: ModelConfig,
        cfg: MhcCfg,
        seed: u64,
        opts: BuildOpts,
    ) -> Result<Self, String> {
        arena_dev!(
            opts.dev,
            cpu => {
                let ctx = synth_ctx(CPU_HW, String::from("cpu"), &opts);
                Trainer::mhc_plan(
                    Cpu, TileSchedule::default(), model, cfg, seed, opts.recipe, &ctx,
                    || Ok(Cpu),
                )
            },
            metal(m, ms) => {
                let ctx = metal_ctx(&m, &opts);
                let fm = m.clone();
                Trainer::mhc_plan(
                    m, ms, model, cfg, seed, opts.recipe, &ctx,
                    move || Ok(fm.clone()),
                )
            },
            cuda(ch, cs) => {
                let ctx = synth_ctx(ch.hw, ch.name.clone(), &opts);
                Trainer::mhc_plan(
                    ch.target(), cs, model, cfg, seed, opts.recipe, &ctx,
                    || Ok(ch.target()),
                )
            },
        )
    }

    /// Dense build that live-tunes every eligible plan kernel against the
    /// autotune `ScheduleManifest` at `manifest` before allocating the arena.
    /// `PlanRecipe::Auto`, non-Metal devices, and `trials == 0` delegate to
    /// [`Self::build_dense`].
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(super) fn dense_tuned(
        graph: GraphSpec,
        cfg: TrainCfg,
        seed: u64,
        opts: BuildOpts,
        manifest: &std::path::Path,
        trials: usize,
    ) -> Result<Self, String> {
        if trials == 0 || opts.recipe == PlanRecipe::Auto {
            return Self::build_dense(graph, cfg, seed, opts);
        }
        let m = match opts.dev {
            ExecDev::Metal => Metal::shared()?,
            ExecDev::Auto => match Metal::shared() {
                Ok(m) => m,
                Err(_) => return Self::build_dense(graph, cfg, seed, opts),
            },
            _ => return Self::build_dense(graph, cfg, seed, opts),
        };
        let ms = TileSchedule::metal4_tops(32, 32, 4, false);
        let rt = std::sync::Arc::clone(m.runtime());
        let tr = metal::objc::rc::autoreleasepool(|| {
            Trainer::dense_tuned(
                rt,
                m.clone(),
                m,
                ms,
                graph,
                cfg,
                seed,
                opts.recipe,
                manifest,
                trials,
            )
        })?;
        Ok(Self::Metal(Box::new(tr)))
    }

    /// `mHC4` build that live-tunes against the autotune `ScheduleManifest` at
    /// `manifest` before allocating the arena.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(super) fn mhc_tuned(
        model: ModelConfig,
        cfg: MhcCfg,
        seed: u64,
        mut opts: BuildOpts,
        manifest: &std::path::Path,
        trials: usize,
    ) -> Result<Self, String> {
        if trials == 0 || opts.recipe == PlanRecipe::Auto {
            opts.manifest = None;
            return Self::build_mhc(model, cfg, seed, opts);
        }
        let m = match opts.dev {
            ExecDev::Metal => Metal::shared()?,
            ExecDev::Auto => match Metal::shared() {
                Ok(m) => m,
                Err(_) => return Self::build_mhc(model, cfg, seed, opts),
            },
            _ => return Self::build_mhc(model, cfg, seed, opts),
        };
        let ms = TileSchedule::metal4_tops(32, 32, 4, false);
        let rt = std::sync::Arc::clone(m.runtime());
        let tr = metal::objc::rc::autoreleasepool(|| {
            Trainer::mhc_tuned(rt, m, ms, model, cfg, seed, opts.recipe, manifest, trials)
        })?;
        Ok(Self::Metal(Box::new(tr)))
    }

    pub(super) fn profile_lrs(
        self,
        tokens: &[u32],
        labels: &[u32],
        lrs: executor::target::GroupLrs,
        eta: f32,
    ) -> Result<(Self, (StepMetrics, StepProfile)), (Option<Self>, String)> {
        map_arena!(self, |tr| tr.profile_lrs(tokens, labels, lrs, eta))
    }

    pub(super) fn check_batch(&self, tokens: &[u32], labels: &[u32]) -> Result<(), String> {
        dispatch_arena!(self, |tr| tr.check_batch(tokens, labels))
    }

    pub(super) fn audit(&self) -> Result<AuditTuple, String> {
        dispatch_arena!(self, |tr| tr.audit())
    }

    pub(super) fn digest(&self) -> Result<String, String> {
        dispatch_arena!(self, |tr| tr.digest())
    }

    pub(super) fn layout(&self) -> Vec<LayoutEntry> {
        dispatch_arena!(self, |tr| tr.layout())
    }

    pub(super) fn param_count(&self) -> usize {
        dispatch_arena!(self, |tr| tr.param_count())
    }

    pub(super) fn group_policy(&self) -> [&'static str; 4] {
        dispatch_arena!(self, |tr| tr.group_policy())
    }

    pub(super) fn stage_policy(&self) -> autotune::train::StageTuple {
        dispatch_arena!(self, |tr| tr.stage_policy())
    }

    pub(super) fn credit_policy(&self) -> bayesop::CreditInfo {
        dispatch_arena!(self, |tr| tr.credit_policy())
    }

    pub(super) fn seq_len(&self) -> usize {
        dispatch_arena!(self, |tr| tr.seq_len())
    }

    pub(super) fn device(&self) -> &'static str {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(_) => "metal",
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(_) => "cuda",
            Self::Cpu(_) => "cpu",
        }
    }
}

impl ExecArena for ArenaBox {
    fn step_run(
        self,
        tokens: &[u32],
        labels: &[u32],
        lr: f32,
        elr: f32,
        eta: f32,
    ) -> Result<(Self, StepMetrics), (Option<Self>, String)> {
        map_arena!(self, |tr| tr.step_run(tokens, labels, lr, elr, eta))
    }

    fn step_lrs(
        self,
        tokens: &[u32],
        labels: &[u32],
        lrs: executor::target::GroupLrs,
        eta: f32,
    ) -> Result<(Self, StepMetrics), (Option<Self>, String)> {
        map_arena!(self, |tr| tr.step_lrs(tokens, labels, lrs, eta))
    }

    fn eval_nll(
        self,
        tokens: &[u32],
        labels: &[u32],
        zero: Option<&[String]>,
    ) -> Result<(Self, f64), (Option<Self>, String)> {
        map_arena!(self, |tr| tr.eval_nll(tokens, labels, zero))
    }

    fn export_bytes(&self) -> Result<Vec<u8>, String> {
        dispatch_arena!(self, |tr| tr.export_bytes())
    }

    fn import_bytes(self, blob: &[u8]) -> Result<Self, (Self, String)> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => match tr.import_bytes(blob) {
                Ok(n) => Ok(Self::Metal(Box::new(n))),
                Err((n, e)) => Err((Self::Metal(Box::new(n)), e)),
            },
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(SendCuda(tr)) => match tr.import_bytes(blob) {
                Ok(n) => Ok(Self::Cuda(SendCuda(Box::new(n)))),
                Err((n, e)) => Err((Self::Cuda(SendCuda(Box::new(n))), e)),
            },
            Self::Cpu(tr) => match tr.import_bytes(blob) {
                Ok(n) => Ok(Self::Cpu(Box::new(n))),
                Err((n, e)) => Err((Self::Cpu(Box::new(n)), e)),
            },
        }
    }

    fn inventory(&self) -> Vec<(String, Vec<usize>)> {
        dispatch_arena!(self, |tr| tr.inventory())
    }

    fn step_count(&self) -> u32 {
        dispatch_arena!(self, |tr| tr.step_count())
    }

    fn plan_stats(&self) -> &PlanStats {
        dispatch_arena!(self, |tr| tr.plan_stats())
    }
}
