//! Pure Stratum-0 model & optimizer configuration synthesis (`ArchKind`,
//! `TrainJob`, `build_spec`, `build_mhc`, `dense_cfg`, `mhc_cfg`).

use std::path::PathBuf;

use super::synthesis::PlanRecipe;
use ::uop::uop::DType;
use bayesop::lower::MhcCfg;
use bayesop::{
    CompileCfg, EmbedOpt, ExpertOpt, GraphSpec, HeadKind, LrSchedule, ModelConfig, NormOpt,
    OptMode, OptPlan, PullMode, TrainCfg, YarnConfig,
};

#[derive(Clone, Copy)]
pub enum ArchKind {
    Dense,
    Mhc4,
}

pub struct TrainJob {
    pub preset: String,
    pub arch: ArchKind,
    pub rounds: u32,
    pub seq_len: u32,
    pub check_int: u32,
    pub save_int: u32,
    pub lr: f32,
    pub elr: f32,
    pub ridge: f32,
    pub decay: f32,
    pub momentum: f32,
    pub sched: LrSchedule,
    pub seed: Option<u64>,
    pub save: Option<PathBuf>,
    pub load: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
    pub history: Option<PathBuf>,
    pub recipe: PlanRecipe,
    pub preflight: bool,
    pub mode: OptMode,
    pub pull: PullMode,
    pub expert_opt: ExpertOpt,
    pub embed_opt: EmbedOpt,
    pub norm_opt: NormOpt,
    pub dtype: Option<DType>,
    pub skip_batches: u32,
    pub kron_rank: u32,
    pub strip_width: u32,
    pub polar_steps: u32,
    pub tied_cap: f32,
    pub ada_ns: bool,
    pub kacz_rows: u32,
    pub kacz_iters: u32,
    pub kacz_vel: f32,
    pub metric_gs: bool,
    pub secant: f32,
    pub layers: Option<u32>,
    pub width: Option<u32>,
    pub q_heads: Option<u32>,
    pub kv_heads: Option<u32>,
    pub head_dim: Option<u32>,
    pub ff_dim: Option<u32>,
    pub experts: Option<u32>,
    pub top_k: Option<u32>,
    pub short_k: u32,
    pub keep: u32,
    pub chunk_rows: Option<u32>,
    /// Optional explicit Optax-modeled [`OptPlan`] (takes precedence over flat
    /// legacy fields when present).
    pub plan: Option<OptPlan>,
}

pub fn pad_vocab(raw_vocab: u32) -> u32 {
    if raw_vocab == 50_257 {
        50_304
    } else if raw_vocab > 64 && !raw_vocab.is_multiple_of(64) {
        raw_vocab.next_multiple_of(64)
    } else {
        raw_vocab
    }
}

pub fn build_spec(job: &TrainJob, raw_vocab: u32) -> GraphSpec {
    let vocab = pad_vocab(raw_vocab);
    let (dl, dd, dqh, dkvh, dff) = if vocab > 65_536 {
        (6, 512, 8, 2, 1024)
    } else if vocab > 1024 {
        (12, 768, 12, 12, 2048)
    } else {
        (2, 64, 4, 2, 128)
    };
    GraphSpec::dense_transformer(
        job.width.unwrap_or(dd),
        job.layers.unwrap_or(dl),
        job.q_heads.unwrap_or(dqh),
        job.kv_heads.unwrap_or(dkvh),
        job.ff_dim.unwrap_or(dff),
        vocab,
    )
}

pub fn build_mhc(job: &TrainJob, raw_vocab: u32) -> ModelConfig {
    let vocab = pad_vocab(raw_vocab);
    let seq = job.seq_len.max(1);
    let (dl, dd, dqh, dkvh, dff, dexp, dtk) = if vocab > 1024 {
        (5, 512, 8, 1, 256, 64, 3)
    } else {
        (2, 64, 4, 2, 64, 4, 2)
    };
    let d_model = job.width.unwrap_or(dd);
    let q_heads = job.q_heads.unwrap_or(dqh);
    let kv_heads = job.kv_heads.unwrap_or(dkvh);
    let head_dim = job.head_dim.unwrap_or((d_model / q_heads.max(1)).max(1));
    let experts = job.experts.unwrap_or(dexp).max(1);
    let top_k = job.top_k.unwrap_or(dtk).clamp(1, experts);
    let layers = job.layers.unwrap_or(dl).max(1);
    let chunk_rows = job.chunk_rows.unwrap_or_else(|| {
        if seq > 65_536 && seq.is_multiple_of(32_768) {
            32_768
        } else {
            seq
        }
    });
    ModelConfig {
        d_model,
        layers,
        kv_anchors: layers.clamp(1, 3),
        q_heads,
        kv_heads,
        head_dim,
        ffn_width: job.ff_dim.unwrap_or(dff),
        experts,
        top_k,
        context: seq,
        chunk_rows,
        yarn: YarnConfig::for_context(4096, seq, 10_000.0),
        head: if job.short_k == 0 {
            HeadKind::ExactSoftmax { vocab }
        } else {
            HeadKind::UniformNegs {
                vocab,
                negs: job.short_k,
            }
        },
        arch: Default::default(),
    }
}

pub fn dense_cfg(job: &TrainJob) -> Result<TrainCfg, String> {
    if job.short_k != 8 {
        return Err("shortlist_k is unsupported for dense arch".into());
    }
    if let Some(plan) = job.plan {
        return TrainCfg::from_plan(
            job.seq_len.max(1),
            plan,
            CompileCfg {
                gemm_dtype: job.dtype,
            },
        );
    }
    let mut cfg = TrainCfg::for_seq(job.seq_len.max(1), job.mode);
    cfg.pull = job.pull;
    cfg.gemm_dtype = job.dtype;
    cfg.ridge = job.ridge;
    cfg.momentum = job.momentum;
    cfg.decay = job.decay;
    cfg.kron_rank = if job.kron_rank == 0 {
        0
    } else {
        job.kron_rank.clamp(1, 32)
    };
    cfg.strip_width = if job.strip_width == 0 {
        0
    } else {
        job.strip_width.clamp(4, 32)
    };
    cfg.polar_steps = job.polar_steps.max(1);
    cfg.tied_cap = job.tied_cap.max(0.0);
    cfg.ada_ns = job.ada_ns;
    if job.kacz_rows > 0 {
        cfg.kacz_rows = job.kacz_rows;
    }
    cfg.kacz_iters = job.kacz_iters;
    cfg.kacz_vel = job.kacz_vel;
    cfg.metric_gs = job.metric_gs;
    cfg.secant = job.secant.max(0.0);
    cfg.embed_opt = job.embed_opt;
    cfg.norm_opt = job.norm_opt;
    Ok(cfg)
}

pub fn mhc_cfg(job: &TrainJob) -> Result<MhcCfg, String> {
    if let Some(plan) = job.plan {
        return MhcCfg::from_plan(
            plan,
            CompileCfg {
                gemm_dtype: job.dtype,
            },
        );
    }
    let mut cfg = MhcCfg {
        mode: job.mode,
        pull: job.pull,
        expert_opt: job.expert_opt,
        embed_opt: job.embed_opt,
        norm_opt: job.norm_opt,
        gemm_dtype: job.dtype,
        ridge: job.ridge,
        momentum: job.momentum,
        decay: job.decay,
        polar_steps: job.polar_steps.max(1),
        kron_rank: if job.kron_rank == 0 {
            0
        } else {
            job.kron_rank.clamp(1, 32)
        },
        strip_width: if job.strip_width == 0 {
            0
        } else {
            job.strip_width.clamp(4, 32)
        },
        ..MhcCfg::default()
    };
    cfg.tied_cap = job.tied_cap.max(0.0);
    cfg.ada_ns = job.ada_ns;
    cfg.kacz_vel = job.kacz_vel.max(0.0);
    cfg.metric_gs = job.metric_gs;
    cfg.secant = job.secant.max(0.0);
    if job.kacz_rows > 0 {
        cfg.kacz_rows = job.kacz_rows;
    } else if matches!(job.pull, PullMode::Eki) {
        cfg.kacz_rows = 32;
    }
    if job.kacz_iters > 0 {
        cfg.kacz_iters = job.kacz_iters;
    } else if matches!(job.pull, PullMode::Eki) {
        cfg.kacz_iters = 1;
    }
    Ok(cfg)
}
