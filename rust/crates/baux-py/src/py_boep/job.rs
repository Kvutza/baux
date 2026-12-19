//! PyO3 entry points for composite checkpoint stores and in-process corpus
//! pretraining (`train_boep`) delegating directly to `baux::train`.

use std::collections::HashMap;
use std::ops::Deref;
use std::path::PathBuf;

use autotune::train::{self, ArchKind, ExecArena, TrainJob as CoreTrainJob, codec};
use baux::semantics::key::Key;
use pyo3::types::PyDict;
use pyo3::{exceptions::PyValueError, prelude::*};

use super::arena::PyArena;
use super::corpus;
use super::parse::{self, ExecDev, OptArgs};
use super::spec;
use super::store;
use super::target::{ArenaBox, BuildOpts};
use crate::py_hash::PyKey;

/// Live tuning trials used when a `manifest_path` is supplied to `train_boep`.
#[cfg(all(target_os = "macos", feature = "metal"))]
const TUNE_TRIALS: usize = 8;

const JOB_KEYS: &[&str] = &[
    "arch",
    "rounds",
    "seq_len",
    "check_interval",
    "save_interval",
    "lr",
    "lr_embed",
    "schedule",
    "seed",
    "key",
    "save_path",
    "load_path",
    "manifest_path",
    "skip_preflight",
    "skip_batches",
    "layers",
    "width",
    "q_heads",
    "kv_heads",
    "head_dim",
    "ff_dim",
    "experts",
    "top_k",
    "shortlist_k",
    "keep_checkpoints",
    "chunk_rows",
];

pub(super) struct TrainJob {
    pub key: Option<Key>,
    inner: CoreTrainJob,
}

impl Deref for TrainJob {
    type Target = CoreTrainJob;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

#[pyfunction]
pub fn checkpoint_steps(root: String) -> PyResult<Vec<u32>> {
    baux::checkpoint::steps(&PathBuf::from(root)).map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn rollback(root: String, step: u32) -> PyResult<Vec<u32>> {
    baux::checkpoint::rollback(&PathBuf::from(root), step).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (items, root, step, keep=0))]
pub fn save_states(
    py: Python<'_>,
    items: Vec<(String, PyRef<'_, PyArena>)>,
    root: String,
    step: u32,
    keep: u32,
) -> PyResult<()> {
    let mut components = Vec::with_capacity(items.len());
    for (name, arena) in &items {
        let (blob, inv) = arena.with_arena(|a| Ok((a.export_bytes()?, a.inventory())))?;
        components.push(baux::checkpoint::Component {
            name: name.clone(),
            blob,
            tensors: inv,
        });
    }
    let path = PathBuf::from(root);
    py.detach(move || baux::checkpoint::save_step(&path, step, &components, keep))
        .map_err(PyValueError::new_err)
}

fn restore_states(items: &[(String, PyRef<'_, PyArena>)], out: Vec<(String, PyArena)>) {
    for (j, (_, new_arena)) in out.into_iter().enumerate() {
        if let Ok(arena_box) = new_arena.take_arena() {
            items[j].1.put_arena(arena_box);
        }
    }
}

#[pyfunction]
#[pyo3(signature = (items, root, step=None))]
pub fn load_states(
    items: Vec<(String, PyRef<'_, PyArena>)>,
    root: String,
    step: Option<u32>,
) -> PyResult<Vec<(String, PyArena)>> {
    let rootp = PathBuf::from(root);
    let resolved = match step {
        Some(s) => s,
        None => baux::checkpoint::latest(&rootp)
            .map_err(PyValueError::new_err)?
            .ok_or_else(|| {
                PyValueError::new_err(format!("no checkpoints under {}", rootp.display()))
            })?,
    };
    let mut out: Vec<(String, PyArena)> = Vec::new();
    for (name, src) in items.iter() {
        let raw = match baux::checkpoint::load_component(&rootp, resolved, name) {
            Ok(r) => r,
            Err(e) => {
                restore_states(&items, out);
                return Err(PyValueError::new_err(e));
            }
        };
        let arena = match src.take_arena() {
            Ok(a) => a,
            Err(e) => {
                restore_states(&items, out);
                return Err(e);
            }
        };
        if let Err(err) = store::check_manifest(&rootp, resolved, name, &raw)
            .and_then(|()| codec::check_inventory(&arena.inventory(), &raw, resolved))
        {
            src.put_arena(arena);
            restore_states(&items, out);
            return Err(PyValueError::new_err(err));
        }
        match arena.import_bytes(&raw) {
            Ok(next) => out.push((name.clone(), PyArena::wrap(next))),
            Err((prev, err)) => {
                src.put_arena(prev);
                restore_states(&items, out);
                return Err(PyValueError::new_err(err));
            }
        }
    }
    Ok(out)
}

fn parse_job(preset: String, kw: Option<&Bound<'_, PyDict>>) -> PyResult<(TrainJob, ExecDev)> {
    let plan = spec::extract_optplan(kw)?;
    let extra = if plan.is_some() {
        spec::EXEC_KEYS
    } else {
        parse::OPT_KEYS
    };
    let mut allowed = Vec::with_capacity(JOB_KEYS.len() + extra.len());
    allowed.extend_from_slice(JOB_KEYS);
    allowed.extend_from_slice(extra);
    parse::check_keys(kw, &allowed, "train_boep")?;
    let (opt, dev, lr, elr, dtype, history, recipe) = if let Some(p) = plan {
        let comp = spec::parse_compile(kw, "bf16")?;
        (
            OptArgs::parse(None, "bf16", 0.05, 0.01, 0)?,
            comp.dev,
            p.lr,
            p.lr_embed,
            comp.compile.gemm_dtype,
            comp.history,
            comp.recipe,
        )
    } else {
        let o = OptArgs::parse(kw, "bf16", 0.05, 0.01, 0)?;
        let dev = o.dev;
        let dtype = o.dtype;
        let history = o.history.clone();
        let recipe = o.recipe;
        let lr = parse::kw_get(kw, "lr", 0.0025f32)?;
        let elr = parse::kw_get(kw, "lr_embed", 0.008f32)?;
        (o, dev, lr, elr, dtype, history, recipe)
    };
    let key = match kw.and_then(|dict| dict.get_item("key").transpose()) {
        Some(Ok(value)) => value
            .extract::<Option<PyRef<'_, PyKey>>>()?
            .map(|key| key.inner),
        Some(Err(error)) => return Err(error),
        None => None,
    };
    let seed = parse::kw_get(kw, "seed", None)?;
    if key.is_some() && seed.is_some() {
        return Err(PyValueError::new_err(
            "key and seed cannot both be provided",
        ));
    }
    let job = CoreTrainJob {
        preset,
        arch: parse::parse_arch(&parse::kw_str(kw, "arch", "dense")?)?,
        rounds: parse::kw_get(kw, "rounds", 24_415u32)?,
        seq_len: parse::kw_get(kw, "seq_len", 32_768u32)?,
        check_int: parse::kw_get(kw, "check_interval", 64u32)?,
        save_int: parse::kw_get(kw, "save_interval", 512u32)?,
        lr,
        elr,
        ridge: opt.ridge,
        decay: opt.decay,
        momentum: opt.momentum,
        sched: parse::parse_sched(&parse::kw_str(kw, "schedule", "wsd")?)?,
        seed,
        save: parse::kw_get::<Option<String>>(kw, "save_path", None)?.map(PathBuf::from),
        load: parse::kw_get::<Option<String>>(kw, "load_path", None)?.map(PathBuf::from),
        manifest: parse::kw_get::<Option<String>>(kw, "manifest_path", None)?.map(PathBuf::from),
        history,
        recipe,
        preflight: !parse::kw_get(kw, "skip_preflight", false)?,
        mode: opt.mode,
        pull: opt.pull,
        expert_opt: opt.expert_opt,
        embed_opt: opt.embed_opt,
        norm_opt: opt.norm_opt,
        dtype,
        skip_batches: parse::kw_get(kw, "skip_batches", 2u32)?,
        kron_rank: opt.kron_rank,
        strip_width: opt.strip_width,
        polar_steps: opt.polar_steps,
        tied_cap: opt.tied_cap,
        ada_ns: opt.ada_ns,
        kacz_rows: parse::kw_get(kw, "kacz_rows", 0u32)?,
        kacz_iters: opt.kacz_iters,
        kacz_vel: opt.kacz_vel,
        metric_gs: opt.metric_gs,
        secant: opt.secant,
        layers: parse::kw_get(kw, "layers", None)?,
        width: parse::kw_get(kw, "width", None)?,
        q_heads: parse::kw_get(kw, "q_heads", None)?,
        kv_heads: parse::kw_get(kw, "kv_heads", None)?,
        head_dim: parse::kw_get(kw, "head_dim", None)?,
        ff_dim: parse::kw_get(kw, "ff_dim", None)?,
        experts: parse::kw_get(kw, "experts", None)?,
        top_k: parse::kw_get(kw, "top_k", None)?,
        short_k: parse::kw_get(kw, "shortlist_k", 8u32)?,
        keep: parse::kw_get(kw, "keep_checkpoints", 0u32)?,
        chunk_rows: parse::kw_get(kw, "chunk_rows", None)?,
        plan,
    };
    Ok((TrainJob { key, inner: job }, dev))
}

/// Runs unified-IR corpus pretraining in-process (`dense` or `mhc4` + `PISA`)
/// identically on `State<Metal>`, `State<Cuda>`, or `State<Cpu>`.
#[pyfunction]
#[pyo3(signature = (preset, **kwargs))]
pub fn train_boep(
    py: Python<'_>,
    preset: String,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<HashMap<String, f64>> {
    let (job, dev) = parse_job(preset, kwargs)?;
    py.detach(move || {
        corpus::exec_job(&job, |raw_vocab, model_seed, batches| {
            let opts = BuildOpts {
                dev,
                recipe: job.recipe,
                history: job.history.clone(),
                manifest: job.manifest.clone(),
                lr: job.lr,
                elr: job.elr,
                batches,
            };
            match job.arch {
                ArchKind::Dense => {
                    let graph = train::build_spec(&job, raw_vocab);
                    let cfg = train::dense_cfg(&job)?;
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    if let Some(path) = job.manifest.as_deref() {
                        return ArenaBox::dense_tuned(
                            graph,
                            cfg,
                            model_seed,
                            opts,
                            path,
                            TUNE_TRIALS,
                        );
                    }
                    ArenaBox::build_dense(graph, cfg, model_seed, opts)
                }
                ArchKind::Mhc4 => {
                    let model = train::build_mhc(&job, raw_vocab);
                    let cfg = train::mhc_cfg(&job)?;
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    if let Some(path) = job.manifest.as_deref() {
                        return ArenaBox::mhc_tuned(
                            model,
                            cfg,
                            model_seed,
                            opts,
                            path,
                            TUNE_TRIALS,
                        );
                    }
                    ArenaBox::build_mhc(model, cfg, model_seed, opts)
                }
            }
        })
    })
    .map_err(PyValueError::new_err)
}
