use super::super::ab::BenchConfig;
use super::super::cache::TuneCache;
use super::super::engine::ContextTuner;
use super::super::ir_metal::IrMetalTarget;
use super::super::manifest as manifest_m;
use super::exec;
use super::wire_sched;
use ::implpool::implpool::ImplPool;
use ::msl::metal::emit_metal;
use ::plan::plan::PlanOp;
use ::schedule::schedule::op_family;
use ::uop::uop as ir_m;
use ::uop::uop::Pattern;
use ::uop::uop::Shape;
use baux::apple_gpu::Runtime;
use baux::config::turbo_enn;
use baux::optimizer_config::CandidateSampler;
use baux::semantics::arena;
use baux::semantics::autotune::ShapeContext;
use baux::strategy::Strategy;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn is_batch(name: &str) -> bool {
    matches!(
        name,
        "batch" | "heads" | "kv_heads" | "experts" | "experts_p1"
    )
}

fn anchor_dim(name: &str, value: u32) -> u64 {
    let lo = if is_batch(name) { 1 } else { 32 };
    arena::anchor_size(u64::from(value), lo, 1 << 20)
}

fn buf_dims(shape: Shape, dims: &[&str], env: &[(&str, u32)]) -> Vec<u64> {
    match shape {
        Shape::Scalar => vec![1],
        Shape::Vec(n) => vec![u64::from(n.resolve_in(dims, env).unwrap_or(0))],
        Shape::Mat(m, n) => vec![
            u64::from(m.resolve_in(dims, env).unwrap_or(0)),
            u64::from(n.resolve_in(dims, env).unwrap_or(0)),
        ],
        Shape::BatchedMat(b, m, n) => vec![
            u64::from(b.resolve_in(dims, env).unwrap_or(0)),
            u64::from(m.resolve_in(dims, env).unwrap_or(0)),
            u64::from(n.resolve_in(dims, env).unwrap_or(0)),
        ],
    }
}

/// Compute an extent-free cache key combining `spec.name`, buffer `SpecBits`
/// (unit-stride mask + power-of-2 divisibility clamped to `16`), and
/// `anchor_size`-bucketed symbolic dimensions so similar aligned shapes reuse
/// compiled binaries and locked manifests.
pub fn spec_key(spec: &ir_m::KernelSpec, env: &[(&str, u32)]) -> String {
    let mut raw = Vec::with_capacity(128);
    raw.extend_from_slice(b"baux-spec-key-v1:");
    raw.extend_from_slice(spec.name.as_bytes());
    raw.push(0);
    raw.extend_from_slice(&(spec.scalars.len() as u32).to_le_bytes());
    raw.extend_from_slice(&(spec.bufs.len() as u32).to_le_bytes());
    for b in &spec.bufs {
        raw.extend_from_slice(wire_sched::dtype_tag(b.dtype).as_bytes());
        raw.push(0);
        let dims = buf_dims(b.shape, &spec.dims, env);
        let bits = arena::ViewSpec::contiguous(&dims, u64::from(b.dtype.bytes()))
            .map(|v| arena::SpecBits::from_view(&v, 4))
            .unwrap_or_default();
        raw.push(bits.stride_one_mask);
        raw.extend_from_slice(&bits.dim_div_log2);
        raw.push(bits.offset_div_log2);
    }
    for &name in &spec.dims {
        let val = ir_m::Dim::Sym(name)
            .resolve_in(&spec.dims, env)
            .unwrap_or(0);
        let bucket = anchor_dim(name, val);
        raw.extend_from_slice(name.as_bytes());
        raw.push(b'=');
        raw.extend_from_slice(&bucket.to_le_bytes());
    }
    let hash = manifest_m::code_digest(&[&raw]);
    format!("{}:{}", spec.name, &hash[..16])
}

fn dense_ctx(spec: &ir_m::KernelSpec, env: &[(&str, u32)]) -> Result<Option<ShapeContext>, String> {
    let res = |d: ir_m::Dim| d.resolve_in(&spec.dims, env);
    let ctx = match &spec.pattern {
        Pattern::Gemm { m, n, k, batch, .. } => ShapeContext::new(
            anchor_dim("m", res(*m)?),
            anchor_dim("n", res(*n)?),
            anchor_dim("batch", res(*batch)?),
            anchor_dim("k", res(*k)?),
        ),
        Pattern::RaggedGemm {
            experts,
            tokens,
            n,
            k,
            ..
        } => ShapeContext::new(
            anchor_dim("tokens", res(*tokens)?),
            anchor_dim("n", res(*n)?),
            anchor_dim("experts", res(*experts)?),
            anchor_dim("k", res(*k)?),
        ),
        Pattern::Map { rows, cols, .. } | Pattern::RowReduce { rows, cols, .. } => {
            ShapeContext::new(
                anchor_dim("m", res(*rows)?),
                anchor_dim("n", res(*cols)?),
                1,
                1,
            )
        }
        Pattern::TopK { rows, cols, k, .. } => ShapeContext::new(
            anchor_dim("m", res(*rows)?),
            anchor_dim("n", res(*cols)?),
            1,
            anchor_dim("k", res(*k)?),
        ),
        Pattern::CsrAccum {
            slots,
            width,
            vocab,
            ..
        } => ShapeContext::new(
            anchor_dim("slots", res(*slots)?),
            anchor_dim("width", res(*width)?),
            1,
            anchor_dim("vocab", res(*vocab)?),
        ),
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            ..
        } => ShapeContext::new(
            anchor_dim("seq_q", res(*seq_q)?),
            anchor_dim("head_dim", res(*head_dim)?),
            anchor_dim("heads", res(*heads)?),
            anchor_dim("seq_kv", res(*seq_kv)?),
        ),
        _ => return Ok(None),
    };
    Ok(Some(ctx))
}

fn shape_ctx(spec: &ir_m::KernelSpec, env: &[(&str, u32)]) -> Result<ShapeContext, String> {
    if let Some(ctx) = dense_ctx(spec, env)? {
        return Ok(ctx);
    }
    let res = |d: ir_m::Dim| d.resolve_in(&spec.dims, env);
    Ok(match &spec.pattern {
        Pattern::BlockSparseAttn {
            seq_q,
            heads,
            head_dim,
            block_size,
            sel_k,
            ..
        }
        | Pattern::SparseAttnPull {
            seq_q,
            heads,
            head_dim,
            block_size,
            sel_k,
            ..
        } => {
            let eff_k = res(*block_size)?.saturating_mul(res(*sel_k)?);
            ShapeContext::new(
                anchor_dim("seq_q", res(*seq_q)?),
                anchor_dim("head_dim", res(*head_dim)?),
                anchor_dim("heads", res(*heads)?),
                anchor_dim("k", eff_k),
            )
        }
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ..
        } => ShapeContext::new(
            anchor_dim("outer", res(*outer)?),
            anchor_dim("reduce", res(*reduce)?),
            anchor_dim("inner", res(*inner)?),
            0,
        ),
        Pattern::SegmentReduce { segments, lane, .. } => ShapeContext::new(
            anchor_dim("segments", res(*segments)?),
            anchor_dim("lane", res(*lane)?),
            1,
            1,
        ),
        Pattern::Scan {
            rows, steps, lane, ..
        } => ShapeContext::new(
            anchor_dim("rows", res(*rows)?),
            anchor_dim("steps", res(*steps)?),
            anchor_dim("lane", res(*lane)?),
            1,
        ),
        Pattern::SmallSpd { batch, dim, .. } => {
            let d = res(*dim)?;
            ShapeContext::new(
                anchor_dim("dim", d),
                anchor_dim("dim", d),
                anchor_dim("batch", res(*batch)?),
                0,
            )
        }
        Pattern::Sink4 { tokens, steps, .. } => ShapeContext::new(
            anchor_dim("tokens", res(*tokens)?),
            anchor_dim("cols", 16),
            anchor_dim("steps", *steps),
            0,
        ),
        Pattern::MhcUpd { tokens, dim, .. } => ShapeContext::new(
            anchor_dim("tokens", res(*tokens)?),
            anchor_dim("dim", res(*dim)?),
            anchor_dim("streams", 4),
            0,
        ),
        _ => unreachable!(),
    })
}

fn spec_src(spec: &ir_m::KernelSpec) -> String {
    let mut canonical = spec.clone();
    canonical.schedule = ir_m::TileSchedule::default().with_hint(spec.schedule.hint);
    emit_metal(&canonical).expect("canonical spec")
}

/// Stable Metal 4 pipeline code digest over every canonical kernel source.
pub(super) fn pipe_digest(specs: &[(ir_m::KernelSpec, ir_m::TileSchedule)]) -> String {
    let sources: Vec<String> = specs.iter().map(|(spec, _)| spec_src(spec)).collect();
    let mut parts: Vec<&[u8]> = Vec::with_capacity(sources.len() + 1);
    parts.push(b"baux-ir-metal4-pipeline-v1");
    for src in &sources {
        parts.push(src.as_bytes());
    }
    manifest_m::code_digest(&parts)
}

fn spec_digest(spec: &ir_m::KernelSpec) -> String {
    let src = spec_src(spec);
    manifest_m::code_digest(&[b"baux-ir-metal4-v1", src.as_bytes()])
}

/// Locked, parity-verified, `0 B`-spill winning schedule for one kernel key.
#[derive(Clone, Debug, PartialEq)]
pub struct LockedSpec {
    pub key: String,
    pub schedule: ir_m::TileSchedule,
    pub p50_ns: f64,
    pub p99_ns: f64,
    pub regs: u32,
    pub smem: u32,
}

/// BAUX Bayesian search algorithm driving [`ManifestTuner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchMode {
    /// TuRBO-ENN with Sobol candidate pool and latency+tail scalarized score.
    TurboEnn,
    /// TuRBO-ENN with RAASP subspace perturbation and latency+tail score.
    #[default]
    Raasp,
    /// 2-objective MORBO (`(p50_ns, p99_ns)`) with RAASP + Chebyshev
    /// rescalarization and guarded interleaved A/B/B/A promotion.
    Morbo,
}

fn cache_sig(spec: &ir_m::KernelSpec, env: &[(&str, u32)]) -> String {
    let mut raw = Vec::with_capacity(96);
    raw.extend_from_slice(spec.name.as_bytes());
    raw.push(0);
    raw.extend_from_slice(&(spec.scalars.len() as u32).to_le_bytes());
    for b in &spec.bufs {
        raw.extend_from_slice(wire_sched::dtype_tag(b.dtype).as_bytes());
        raw.push(0);
        let dims = buf_dims(b.shape, &spec.dims, env);
        let bits = arena::ViewSpec::contiguous(&dims, u64::from(b.dtype.bytes()))
            .map(|v| arena::SpecBits::from_view(&v, 4))
            .unwrap_or_default();
        raw.push(bits.stride_one_mask);
        raw.extend_from_slice(&bits.dim_div_log2);
        raw.push(bits.offset_div_log2);
    }
    manifest_m::code_digest(&[&raw])
}

/// Manifest-locked multi-kernel BAUX autotuner over live Apple Metal 4.
///
/// Combines extent-free `SpecBits` + `anchor_size` cache keys,
/// `ScheduleManifest` persistence, `0 B` spill + `0` FP atomic + CPU parity
/// gates, interleaved `A/B/B/A` timing, and `TuRBO-ENN` / `RAASP` / `MORBO`
/// latency+tail optimization.
pub struct ManifestTuner {
    pub(crate) rt: Arc<Runtime>,
    pub(crate) trials: usize,
    pub(crate) mode: SearchMode,
    pub(crate) bench: BenchConfig,
    pub(crate) roofline: f64,
    pub(crate) batch_reps: usize,
    pub(crate) manifest: Option<PathBuf>,
    pub(crate) digest: Option<String>,
    pub(crate) caches: HashMap<String, TuneCache>,
    pub(crate) pool: ImplPool,
}

/// Alias matching IR-level multi-kernel autotuner naming.
pub type IrManifestTuner = ManifestTuner;

impl ManifestTuner {
    /// Construct a manifest-locked autotuner with interleaved `A/B/B/A`
    /// (`warmup: 4, pairs: 4, iters: 4`) and `0.90` roofline early-stop.
    /// Tail weight is kept small so a single p99 outlier does not promote a
    /// slower median schedule; p99 regression remains guarded by `max_tail`.
    pub fn new(rt: Arc<Runtime>) -> Self {
        Self {
            rt,
            trials: 12,
            mode: SearchMode::Raasp,
            bench: BenchConfig {
                warmup: 4,
                pairs: 4,
                iters: 4,
                tail_weight: 0.0,
                ..BenchConfig::default()
            },
            roofline: 0.90,
            batch_reps: 4,
            manifest: None,
            digest: None,
            caches: HashMap::new(),
            pool: ImplPool::new(),
        }
    }

    #[must_use]
    pub fn with_trials(mut self, trials: usize) -> Self {
        self.trials = trials.max(4);
        self
    }

    #[must_use]
    pub fn with_mode(mut self, mode: SearchMode) -> Self {
        self.mode = mode;
        self
    }

    #[must_use]
    pub fn with_bench(mut self, bench: BenchConfig) -> Self {
        self.bench = bench;
        self
    }

    #[must_use]
    pub fn with_roofline(mut self, target_eff: f64) -> Self {
        self.roofline = target_eff;
        self
    }

    #[must_use]
    pub fn with_reps(mut self, batch_reps: usize) -> Self {
        self.batch_reps = batch_reps.max(1);
        self
    }

    #[must_use]
    pub fn with_manifest(mut self, path: impl Into<PathBuf>) -> Self {
        self.manifest = Some(path.into());
        self
    }

    /// Bind an explicit content-addressed pipeline digest so a manifest stays
    /// locked across profile-guided subsets of the same kernel pipeline.
    #[must_use]
    pub fn with_digest(mut self, digest: impl Into<String>) -> Self {
        self.digest = Some(digest.into());
        self
    }

    fn search_one(
        mut self,
        spec: ir_m::KernelSpec,
        env: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
        ctx: ShapeContext,
        digest: &str,
    ) -> Result<(Self, exec::SearchOut), String> {
        let name = spec.name;
        let sig = cache_sig(&spec, &env);
        let (f32s, u32s) = exec::synth_bufs(&spec, &env)?;
        let target = IrMetalTarget::new(spec, env, scalars, f32s, u32s, self.batch_reps)?;
        let bench = if target.is_heavy() {
            BenchConfig {
                warmup: 1,
                pairs: 3,
                iters: 1,
                rel_margin: self.bench.rel_margin.max(0.05),
                ..self.bench
            }
        } else {
            self.bench
        };
        let out = match self.mode {
            SearchMode::Morbo => exec::tune_morbo(
                &target,
                ctx,
                self.trials,
                bench,
                self.roofline,
                digest,
                &mut self.pool,
            )
            .map_err(|e| format!("{name}: {e}"))?,
            SearchMode::TurboEnn | SearchMode::Raasp => {
                let mut opt_cfg = turbo_enn();
                opt_cfg.candidates.candidate_rv = match self.mode {
                    SearchMode::TurboEnn => CandidateSampler::Sobol,
                    SearchMode::Raasp | SearchMode::Morbo => CandidateSampler::RAASP,
                };
                let cache = self.caches.remove(&sig).unwrap_or_else(TuneCache::memory);
                let tuner = ContextTuner::new(target, cache, bench)
                    .with_optimizer(opt_cfg, Strategy::turbo())
                    .roofline_stop(self.roofline)
                    .with_domain(digest.as_bytes());
                let (next_tuner, rep) = tuner
                    .tune(ctx, self.trials)
                    .map_err(|e| format!("{name}: {e}"))?;
                self.caches.insert(sig, next_tuner.cache().clone());
                exec::SearchOut {
                    schedule: rep.winner,
                    sample: rep.sample,
                    stats: rep.stats,
                    floor_ns: rep.floor_ns,
                    eff: rep.eff,
                }
            }
        };
        if out.stats.spill_bytes > 0 || out.stats.fp_atomics > 0 {
            return Err(format!(
                "tuned schedule violated determinism gate (spill={}B, fp_atomics={})",
                out.stats.spill_bytes, out.stats.fp_atomics
            ));
        }
        Ok((self, out))
    }

    /// Resolve a locked schedule from the manifest on `(key, code_digest)` hit
    /// or tune, verify (`0 B` spills, `0` FP atomics, CPU parity), and persist.
    #[must_use = "updated ManifestTuner carries contextual cache state"]
    pub fn tune_one(
        self,
        spec: ir_m::KernelSpec,
        env: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
    ) -> Result<(Self, LockedSpec), String> {
        spec.validate()?;
        let key = spec_key(&spec, &env);
        let ctx = shape_ctx(&spec, &env)?;
        let digest = spec_digest(&spec);
        let arch = exec::arch_tag(self.rt.info().target);

        let hit = self
            .manifest
            .as_deref()
            .and_then(|path| manifest_m::load_manifest(path).ok())
            .filter(|man| man.verify_lock("metal4", arch, &digest).is_ok())
            .and_then(|man| {
                let entry = man.lookup(&key, ctx)?;
                let schedule = wire_sched::parse_sched(&entry.winner).ok()?;
                Some(LockedSpec {
                    key: key.clone(),
                    schedule,
                    p50_ns: entry.p50_ns,
                    p99_ns: entry.p99_ns,
                    regs: entry.regs,
                    smem: entry.smem,
                })
            });
        if let Some(locked) = hit {
            return Ok((self, locked));
        }

        let family = op_family(&spec).tag().to_owned();
        let (this, out) = self.search_one(spec, env, scalars, ctx, &digest)?;
        let entry = manifest_m::ManifestEntry {
            op: key.clone(),
            family,
            n: ctx.n,
            d: ctx.d,
            batch: ctx.batch,
            k: ctx.k,
            winner: wire_sched::encode_sched(out.schedule),
            regs: out.stats.regs,
            smem: out.stats.smem,
            spill_bytes: out.stats.spill_bytes,
            fp_atomics: out.stats.fp_atomics,
            parity_err: 0.0,
            floor_ns: out.floor_ns,
            p50_ns: out.sample.p50_ns,
            p99_ns: out.sample.p99_ns,
            eff: out.eff,
        };
        if let Some(path) = &this.manifest {
            let base = manifest_m::load_manifest(path)
                .ok()
                .filter(|m| m.verify_lock("metal4", arch, &digest).is_ok())
                .unwrap_or_else(|| {
                    manifest_m::ScheduleManifest::new("metal4", &this.rt.info().name, arch, &digest)
                });
            manifest_m::save_manifest(path, &base.upsert(entry))?;
        }
        let locked = LockedSpec {
            key,
            schedule: out.schedule,
            p50_ns: out.sample.p50_ns,
            p99_ns: out.sample.p99_ns,
            regs: out.stats.regs,
            smem: out.stats.smem,
        };
        Ok((this, locked))
    }

    /// Tune or resolve a multi-kernel pipeline locked under ONE combined
    /// [`ScheduleManifest`] code digest.
    #[must_use = "updated ManifestTuner carries contextual cache state"]
    pub fn tune_all(mut self, specs: Vec<SpecItem>) -> Result<(Self, Vec<LockedSpec>), String> {
        let mut meta = Vec::with_capacity(specs.len());
        let mut sources = Vec::with_capacity(specs.len());
        for (spec, env, _) in &specs {
            spec.validate()?;
            let key = spec_key(spec, env);
            let ctx = shape_ctx(spec, env)?;
            sources.push(spec_src(spec));
            meta.push((key, ctx));
        }
        let mut parts: Vec<&[u8]> = Vec::with_capacity(sources.len() + 1);
        parts.push(b"baux-ir-metal4-pipeline-v1");
        for src in &sources {
            parts.push(src.as_bytes());
        }
        let digest = self
            .digest
            .clone()
            .unwrap_or_else(|| manifest_m::code_digest(&parts));
        let arch = exec::arch_tag(self.rt.info().target);

        let existing = self
            .manifest
            .as_deref()
            .and_then(|p| manifest_m::load_manifest(p).ok())
            .filter(|m| m.verify_lock("metal4", arch, &digest).is_ok());

        if let Some(man) = &existing {
            let mut hits = Vec::with_capacity(meta.len());
            let mut all_hit = true;
            for (key, ctx) in &meta {
                if let Some(entry) = man.lookup(key, *ctx)
                    && let Ok(schedule) = wire_sched::parse_sched(&entry.winner)
                {
                    hits.push(LockedSpec {
                        key: key.clone(),
                        schedule,
                        p50_ns: entry.p50_ns,
                        p99_ns: entry.p99_ns,
                        regs: entry.regs,
                        smem: entry.smem,
                    });
                } else {
                    all_hit = false;
                    break;
                }
            }
            if all_hit {
                return Ok((self, hits));
            }
        }

        let mut man = existing.unwrap_or_else(|| {
            manifest_m::ScheduleManifest::new("metal4", &self.rt.info().name, arch, &digest)
        });
        let mut locked = Vec::with_capacity(specs.len());
        for ((spec, env, scalars), (key, ctx)) in specs.into_iter().zip(meta) {
            if let Some(entry) = man.lookup(&key, ctx)
                && let Ok(schedule) = wire_sched::parse_sched(&entry.winner)
            {
                locked.push(LockedSpec {
                    key,
                    schedule,
                    p50_ns: entry.p50_ns,
                    p99_ns: entry.p99_ns,
                    regs: entry.regs,
                    smem: entry.smem,
                });
                continue;
            }
            let family = op_family(&spec).tag().to_owned();
            let (next_self, out) = self.search_one(spec, env, scalars, ctx, &digest)?;
            self = next_self;
            let entry = manifest_m::ManifestEntry {
                op: key.clone(),
                family: family.clone(),
                n: ctx.n,
                d: ctx.d,
                batch: ctx.batch,
                k: ctx.k,
                winner: wire_sched::encode_sched(out.schedule),
                regs: out.stats.regs,
                smem: out.stats.smem,
                spill_bytes: out.stats.spill_bytes,
                fp_atomics: out.stats.fp_atomics,
                parity_err: 0.0,
                floor_ns: out.floor_ns,
                p50_ns: out.sample.p50_ns,
                p99_ns: out.sample.p99_ns,
                eff: out.eff,
            };
            super::super::trace::record_meta(
                "metal4",
                &key,
                &family,
                out.stats.regs,
                out.stats.smem,
                out.stats.spill_bytes,
                out.sample.p50_ns,
                out.floor_ns,
                out.eff,
            );
            man = man.upsert(entry);
            locked.push(LockedSpec {
                key,
                schedule: out.schedule,
                p50_ns: out.sample.p50_ns,
                p99_ns: out.sample.p99_ns,
                regs: out.stats.regs,
                smem: out.stats.smem,
            });
        }
        if let Some(path) = &self.manifest {
            manifest_m::save_manifest(path, &man)?;
        }
        Ok((self, locked))
    }
}

/// Total element count of the widest buffer in `spec` at `env`, used to skip
/// tiny kernels that cannot amortize a live tuning search.
fn work_elems(spec: &ir_m::KernelSpec, env: &[(&'static str, u32)]) -> u64 {
    spec.bufs
        .iter()
        .map(|b| {
            buf_dims(b.shape, &spec.dims, env)
                .into_iter()
                .product::<u64>()
        })
        .max()
        .unwrap_or(0)
}

/// Scalar CPU-oracle operation count for `spec` at `env`, used to avoid
/// multi-second single-threaded CPU reference evaluations on huge vocab GEMMs.
fn cpu_ops(spec: &ir_m::KernelSpec, env: &[(&'static str, u32)], work: u64) -> u64 {
    if let Pattern::Gemm { batch, m, n, k, .. } = &spec.pattern {
        let res = |d: ir_m::Dim| u64::from(d.resolve_in(&spec.dims, env).unwrap_or(0));
        res(*batch)
            .saturating_mul(res(*m))
            .saturating_mul(res(*n))
            .saturating_mul(res(*k))
    } else {
        work
    }
}

const MIN_WORK: u64 = 1024;
const MAX_WORK: u64 = 4_194_304;
const MAX_OPS: u64 = 67_108_864;

/// Tune every unique `Map` / `RowReduce` / `AxisReduce` / `Gemm` kernel in a
/// live Metal 4 [`CompiledPlan`](::plan::plan::CompiledPlan) against
/// ONE SHA-256 [`ScheduleManifest`](manifest_m::ScheduleManifest), locking the
/// winning schedules back into `specs` before `State::new`. Kernels with fewer
/// than `1024` work elements or above the live CPU-oracle cap (`4M` elements /
/// `64M` MACs) are skipped, and an already-locked manifest hits without
/// re-searching.
pub type SpecItem = (ir_m::KernelSpec, Vec<(&'static str, u32)>, Vec<f32>);

pub fn tune_plan(
    rt: Arc<Runtime>,
    plan: &::plan::plan::CompiledPlan,
    specs: &mut [(ir_m::KernelSpec, ir_m::TileSchedule)],
    manifest: &Path,
    trials: usize,
) -> Result<usize, String> {
    type BestSite = (u64, Vec<(&'static str, u32)>, Vec<f32>);
    let mut best: Vec<Option<BestSite>> = vec![None; specs.len()];
    for step in &plan.steps {
        let PlanOp::Kernel {
            spec_idx,
            dims,
            scalars,
            ..
        } = &step.op
        else {
            continue;
        };
        let Some((spec, _)) = specs.get(*spec_idx) else {
            continue;
        };
        if !matches!(
            spec.pattern,
            Pattern::Map { .. }
                | Pattern::RowReduce { .. }
                | Pattern::AxisReduce { .. }
                | Pattern::Gemm { .. }
        ) {
            continue;
        }
        let work = work_elems(spec, dims);
        if !(MIN_WORK..=MAX_WORK).contains(&work) || cpu_ops(spec, dims, work) > MAX_OPS {
            continue;
        }
        if best[*spec_idx].as_ref().is_none_or(|(w, _, _)| work > *w) {
            best[*spec_idx] = Some((work, dims.clone(), scalars.clone()));
        }
    }
    let mut idxs = Vec::new();
    let mut items = Vec::new();
    for (idx, slot) in best.into_iter().enumerate() {
        if let Some((_, env, scalars)) = slot {
            idxs.push(idx);
            items.push((specs[idx].0.clone(), env, scalars));
        }
    }
    if items.is_empty() {
        return Ok(0);
    }
    let (_, locked) = ManifestTuner::new(rt)
        .with_manifest(manifest)
        .with_trials(trials.max(4))
        .tune_all(items)?;
    let mut updated = 0usize;
    for (idx, win) in idxs.into_iter().zip(locked) {
        let prev = specs[idx].0.schedule;
        let next = win.schedule.keep_hint(prev.hint);
        specs[idx].0.schedule = next;
        if specs[idx].0.validate().is_ok() {
            specs[idx].1 = next;
            updated += 1;
        } else {
            specs[idx].0.schedule = prev;
        }
    }
    Ok(updated)
}

/// Tune `spec` at `(env, scalars)` on live Apple Metal 4 using BAUX
/// `ContextTuner` (`RAASP` + `TuRBO-ENN`, `roofline_stop(0.90)`, interleaved
/// `A/B/B/A` timing), or hit a locked `ScheduleManifest` on `(key,
/// code_digest)` without re-searching.
pub fn tune_spec(
    rt: Arc<Runtime>,
    spec: ir_m::KernelSpec,
    env: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    trials: usize,
    manifest_path: Option<&Path>,
) -> Result<LockedSpec, String> {
    let mut tuner = ManifestTuner::new(rt).with_trials(trials);
    if let Some(path) = manifest_path {
        tuner = tuner.with_manifest(path);
    }
    let (_, locked) = tuner.tune_one(spec, env, scalars)?;
    Ok(locked)
}
