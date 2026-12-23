//! Linear-ownership PyO3 `Arena` and `Pending` classes over `ArenaBox`.

use std::path::PathBuf;
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::Instant;

use autotune::train::{self, ExecArena};
use baux::semantics::bayes_op::{
    AttnKind, BoepConfig, FfnKind, GraphSpec, HeadKind, ModelArch, ModelConfig, YarnConfig,
};
use baux::semantics::key;
use numpy::PyReadonlyArray1;
use pyo3::types::{PyBytes, PyDict};
use pyo3::{exceptions::PyValueError, prelude::*};

use super::parse::{self, OptArgs};
use super::spec;
use super::store;
use super::target::{ArenaBox, BuildOpts};
use crate::py_hash::PyKey;
use bayesop::TrainCfg;
use bayesop::lower::MhcCfg;

const MHC_KEYS: &[&str] = &[
    "layers",
    "d_model",
    "q_heads",
    "kv_heads",
    "head_dim",
    "ffn_width",
    "experts",
    "top_k",
    "vocab",
    "context",
    "shortlist_k",
    "seed",
    "key",
    "chunk_rows",
    "attn",
    "block_size",
    "sel_k",
    "capacity",
    "layer_order",
];

/// Pending asynchronous unified-IR training step returning `(Arena, metrics)`.
#[pyclass(name = "Pending", frozen)]
pub struct PyPending {
    inner: Mutex<Option<JoinHandle<Result<(ArenaBox, train::MetricsTuple), String>>>>,
}

#[pymethods]
impl PyPending {
    #[getter]
    fn done(&self) -> PyResult<bool> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("pending handle lock poisoned"))?;
        Ok(guard.as_ref().is_none_or(JoinHandle::is_finished))
    }

    fn wait(&self, py: Python<'_>) -> PyResult<(PyArena, train::MetricsTuple)> {
        let handle = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("pending handle lock poisoned"))?
            .take()
            .ok_or_else(|| PyValueError::new_err("pending handle was already waited on"))?;
        let res = py.detach(move || {
            handle
                .join()
                .map_err(|_| String::from("resident training worker panicked"))?
        });
        let (arena, metrics) = res.map_err(PyValueError::new_err)?;
        Ok((PyArena::wrap(arena), metrics))
    }
}

/// Pure linear-ownership unified-IR model arena (`Dense` or `mHC4` + `PISA`) on
/// Apple Metal 4, NVIDIA CUDA Tile IR, or CPU.
#[pyclass(name = "Arena", frozen)]
pub struct PyArena {
    inner: Mutex<Option<ArenaBox>>,
}

impl PyArena {
    pub(super) fn wrap(arena: ArenaBox) -> Self {
        Self {
            inner: Mutex::new(Some(arena)),
        }
    }

    pub(super) fn with_arena<R>(
        &self,
        f: impl FnOnce(&ArenaBox) -> Result<R, String>,
    ) -> PyResult<R> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("model state lock poisoned"))?;
        let arena = guard.as_ref().ok_or_else(parse::consumed_err)?;
        f(arena).map_err(PyValueError::new_err)
    }

    pub(super) fn take_arena(&self) -> PyResult<ArenaBox> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("model state lock poisoned"))?;
        guard.take().ok_or_else(parse::consumed_err)
    }

    pub(super) fn put_arena(&self, arena: ArenaBox) {
        if let Ok(mut guard) = self.inner.lock() {
            *guard = Some(arena);
        }
    }

    /// Linearly donates this arena through `f` off the GIL, restoring it
    /// undamaged whenever `f` returns `Err((Some(arena), err))`.
    fn donate<R, F>(&self, py: Python<'_>, f: F) -> PyResult<(Self, R)>
    where
        F: FnOnce(ArenaBox) -> Result<(ArenaBox, R), (Option<ArenaBox>, String)> + Send,
        R: Send,
    {
        let arena = self.take_arena()?;
        match py.detach(move || f(arena)) {
            Ok((next, out)) => Ok((Self::wrap(next), out)),
            Err((maybe, err)) => {
                if let Some(prev) = maybe {
                    self.put_arena(prev);
                }
                Err(PyValueError::new_err(err))
            }
        }
    }
}

fn parse_mhcmodel(kw: Option<&Bound<'_, PyDict>>) -> PyResult<(ModelConfig, u64)> {
    let layers: u32 = parse::kw_get(kw, "layers", 5)?;
    let d_model: u32 = parse::kw_get(kw, "d_model", 512)?;
    let q_heads: u32 = parse::kw_get(kw, "q_heads", 8)?;
    let kv_heads: u32 = parse::kw_get(kw, "kv_heads", 1)?;
    let head_dim: u32 = parse::kw_get(kw, "head_dim", 64)?;
    let ffn_width: u32 = parse::kw_get(kw, "ffn_width", 256)?;
    let experts = parse::kw_get(kw, "experts", 64u32)?.max(1);
    let top_k = parse::kw_get(kw, "top_k", 3u32)?.clamp(1, experts);
    let vocab = parse::kw_get(kw, "vocab", 262_144u32)?.max(1);
    let ctx = parse::kw_get(kw, "context", 32_768u32)?.max(1);
    let shortlist_k: u32 = parse::kw_get(kw, "shortlist_k", 8)?;
    let seed_opt: Option<u64> = parse::kw_get(kw, "seed", None)?;
    let key = match kw.and_then(|dict| dict.get_item("key").transpose()) {
        Some(Ok(value)) => value
            .extract::<Option<PyRef<'_, PyKey>>>()?
            .map(|key| key.inner),
        Some(Err(error)) => return Err(error),
        None => None,
    };
    if key.is_some() && seed_opt.is_some() {
        return Err(PyValueError::new_err(
            "key and seed cannot both be provided",
        ));
    }
    let seed = match (key, seed_opt) {
        (Some(k), None) => BoepConfig::from_key(key::AffineKey::from_key(k)).model_seed,
        (None, Some(seed)) => seed,
        (None, None) => BoepConfig::entropy().model_seed,
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "key and seed cannot both be provided",
            ));
        }
    };
    let chunk_rows: Option<u32> = parse::kw_get(kw, "chunk_rows", None)?;
    let chunk = chunk_rows.unwrap_or_else(|| {
        if ctx > 65_536 && ctx.is_multiple_of(32_768) {
            32_768
        } else {
            ctx
        }
    });
    let head = if shortlist_k == 0 {
        HeadKind::ExactSoftmax { vocab }
    } else {
        HeadKind::UniformNegs {
            vocab,
            negs: shortlist_k,
        }
    };
    let attn_name: String = parse::kw_get(kw, "attn", String::from("localwindow"))?;
    let block_size = parse::kw_get(kw, "block_size", 64u32)?;
    let sel_k = parse::kw_get(kw, "sel_k", 8u32)?;
    let attn = match attn_name.as_str() {
        "localwindow" => AttnKind::LocalWindow { block_size, sel_k },
        "quest" => AttnKind::Quest { block_size, sel_k },
        "pisa" => AttnKind::Pisa { block_size, sel_k },
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported attention {other:?}; expected 'localwindow', 'quest', or 'pisa'"
            )));
        }
    };
    let capacity = parse::kw_get(kw, "capacity", 1.5f32)?;
    let layer_order: Option<Vec<u32>> = parse::kw_get(kw, "layer_order", None)?;
    let arch = ModelArch {
        attn,
        ffn: FfnKind::SharedMoe {
            shared: 1,
            capacity,
        },
        layer_order: layer_order.unwrap_or_default(),
        ..ModelArch::default()
    };
    let model = ModelConfig {
        d_model,
        layers,
        kv_anchors: layers.min(3).max(1),
        q_heads,
        kv_heads,
        head_dim,
        ffn_width,
        experts,
        top_k,
        context: ctx,
        chunk_rows: chunk,
        yarn: YarnConfig::for_context(4096, ctx, 10_000.0),
        head,
        arch,
    };
    Ok((model, seed))
}

#[pymethods]
impl PyArena {
    #[staticmethod]
    #[pyo3(signature = (
        layers, width, q_heads, kv_heads, ff_width, vocab, seq_len, seed, **kwargs
    ))]
    fn dense(
        py: Python<'_>,
        layers: u32,
        width: u32,
        q_heads: u32,
        kv_heads: u32,
        ff_width: u32,
        vocab: u32,
        seq_len: u32,
        seed: u64,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let graph = GraphSpec::dense_transformer(width, layers, q_heads, kv_heads, ff_width, vocab);
        let (cfg, opts) = if let Some(plan) = spec::extract_optplan(kwargs)? {
            parse::check_keys(kwargs, spec::EXEC_KEYS, "Arena.dense")?;
            let comp = spec::parse_compile(kwargs, "bf16")?;
            let cfg =
                TrainCfg::from_plan(seq_len, plan, comp.compile).map_err(PyValueError::new_err)?;
            (
                cfg,
                BuildOpts::from_opt(comp.dev, comp.recipe, comp.history, comp.manifest),
            )
        } else {
            parse::check_keys(kwargs, parse::OPT_KEYS, "Arena.dense")?;
            let opt = OptArgs::parse(kwargs, "bf16", 0.05, 0.0, 0)?;
            (
                opt.into_traincfg(seq_len),
                BuildOpts::from_opt(opt.dev, opt.recipe, opt.history, opt.manifest),
            )
        };
        let arena = py
            .detach(move || ArenaBox::build_dense(graph, cfg, seed, opts))
            .map_err(PyValueError::new_err)?;
        Ok(Self::wrap(arena))
    }

    #[staticmethod]
    #[pyo3(signature = (**kwargs))]
    fn mhc(py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let (cfg, opts) = if let Some(plan) = spec::extract_optplan(kwargs)? {
            let mut allowed = Vec::with_capacity(MHC_KEYS.len() + spec::EXEC_KEYS.len());
            allowed.extend_from_slice(MHC_KEYS);
            allowed.extend_from_slice(spec::EXEC_KEYS);
            parse::check_keys(kwargs, &allowed, "Arena.mhc")?;
            let comp = spec::parse_compile(kwargs, "f32")?;
            let cfg = MhcCfg::from_plan(plan, comp.compile).map_err(PyValueError::new_err)?;
            (
                cfg,
                BuildOpts::from_opt(comp.dev, comp.recipe, comp.history, comp.manifest),
            )
        } else {
            let mut allowed = Vec::with_capacity(MHC_KEYS.len() + parse::OPT_KEYS.len());
            allowed.extend_from_slice(MHC_KEYS);
            allowed.extend_from_slice(parse::OPT_KEYS);
            parse::check_keys(kwargs, &allowed, "Arena.mhc")?;
            let opt = OptArgs::parse(kwargs, "f32", 0.01, 0.0, 2)?;
            (
                opt.into_mhccfg(),
                BuildOpts::from_opt(opt.dev, opt.recipe, opt.history, opt.manifest),
            )
        };
        let (model, seed) = parse_mhcmodel(kwargs)?;
        let arena = py
            .detach(move || {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                if let Some(path) = opts.manifest.clone() {
                    return ArenaBox::mhc_tuned(model, cfg, seed, opts, &path, 24);
                }
                ArenaBox::build_mhc(model, cfg, seed, opts)
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self::wrap(arena))
    }

    #[pyo3(signature = (tokens, labels, lr, lr_embed, eta=1.0, lr_experts=None, lr_norms=None))]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        py: Python<'_>,
        tokens: PyReadonlyArray1<'_, u32>,
        labels: PyReadonlyArray1<'_, u32>,
        lr: f32,
        lr_embed: f32,
        eta: f32,
        lr_experts: Option<f32>,
        lr_norms: Option<f32>,
    ) -> PyResult<(Self, train::MetricsTuple)> {
        let toks = parse::to_u32vec(&tokens, "tokens")?;
        let lbls = parse::to_u32vec(&labels, "labels")?;
        let lrs = executor::target::GroupLrs {
            trunk: lr,
            experts: lr_experts.unwrap_or(lr),
            embed: lr_embed,
            norms: lr_norms.unwrap_or(lr_embed),
        };
        self.with_arena(|a| a.check_batch(&toks, &lbls))?;
        self.donate(py, move |a| {
            let t0 = Instant::now();
            let (next, out) = a.step_lrs(&toks, &lbls, lrs, eta)?;
            Ok((next, out.with_wall(t0.elapsed().as_secs_f64() * 1000.0)))
        })
    }

    #[pyo3(signature = (tokens, labels, lr, lr_embed, eta=1.0, lr_experts=None, lr_norms=None))]
    #[allow(clippy::too_many_arguments)]
    fn profile(
        &self,
        py: Python<'_>,
        tokens: PyReadonlyArray1<'_, u32>,
        labels: PyReadonlyArray1<'_, u32>,
        lr: f32,
        lr_embed: f32,
        eta: f32,
        lr_experts: Option<f32>,
        lr_norms: Option<f32>,
    ) -> PyResult<(Self, train::MetricsTuple, train::ProfileTuple)> {
        let toks = parse::to_u32vec(&tokens, "tokens")?;
        let lbls = parse::to_u32vec(&labels, "labels")?;
        let lrs = executor::target::GroupLrs {
            trunk: lr,
            experts: lr_experts.unwrap_or(lr),
            embed: lr_embed,
            norms: lr_norms.unwrap_or(lr_embed),
        };
        self.with_arena(|a| a.check_batch(&toks, &lbls))?;
        let (next, (met, prof)) = self.donate(py, move |a| {
            let t0 = Instant::now();
            let (next, (out, prof)) = a.profile_lrs(&toks, &lbls, lrs, eta)?;
            let wall = t0.elapsed().as_secs_f64() * 1000.0;
            Ok((next, (out.with_wall(wall), train::profile_tuple(prof))))
        })?;
        Ok((next, met, prof))
    }

    #[pyo3(signature = (tokens, labels, lr, lr_embed, eta=1.0, lr_experts=None, lr_norms=None))]
    #[allow(clippy::too_many_arguments)]
    fn submit(
        &self,
        tokens: PyReadonlyArray1<'_, u32>,
        labels: PyReadonlyArray1<'_, u32>,
        lr: f32,
        lr_embed: f32,
        eta: f32,
        lr_experts: Option<f32>,
        lr_norms: Option<f32>,
    ) -> PyResult<PyPending> {
        let toks = parse::to_u32vec(&tokens, "tokens")?;
        let lbls = parse::to_u32vec(&labels, "labels")?;
        let lrs = executor::target::GroupLrs {
            trunk: lr,
            experts: lr_experts.unwrap_or(lr),
            embed: lr_embed,
            norms: lr_norms.unwrap_or(lr_embed),
        };
        self.with_arena(|a| a.check_batch(&toks, &lbls))?;
        let arena = self.take_arena()?;
        let handle = std::thread::spawn(move || {
            let t0 = Instant::now();
            let (next, out) = arena.step_lrs(&toks, &lbls, lrs, eta).map_err(|(_, e)| e)?;
            Ok((next, out.with_wall(t0.elapsed().as_secs_f64() * 1000.0)))
        });
        Ok(PyPending {
            inner: Mutex::new(Some(handle)),
        })
    }

    #[pyo3(signature = (tokens, labels, zero=None))]
    fn loss(
        &self,
        py: Python<'_>,
        tokens: PyReadonlyArray1<'_, u32>,
        labels: PyReadonlyArray1<'_, u32>,
        zero: Option<Vec<String>>,
    ) -> PyResult<f64> {
        let toks = parse::to_u32vec(&tokens, "tokens")?;
        let lbls = parse::to_u32vec(&labels, "labels")?;
        let arena = self.take_arena()?;
        match py.detach(move || arena.eval_nll(&toks, &lbls, zero.as_deref())) {
            Ok((next, nll)) => {
                self.put_arena(next);
                Ok(nll)
            }
            Err((maybe, err)) => {
                if let Some(prev) = maybe {
                    self.put_arena(prev);
                }
                Err(PyValueError::new_err(err))
            }
        }
    }

    fn stats(&self, py: Python<'_>) -> PyResult<train::AuditTuple> {
        py.detach(|| self.with_arena(ArenaBox::audit))
    }

    fn save_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| self.with_arena(ExecArena::export_bytes))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn load_bytes(&self, py: Python<'_>, blob: &[u8]) -> PyResult<Self> {
        let raw = blob.to_vec();
        let (next, ()) = self.donate(py, move |a| match a.import_bytes(&raw) {
            Ok(next) => Ok((next, ())),
            Err((prev, err)) => Err((Some(prev), err)),
        })?;
        Ok(next)
    }

    fn save_store(&self, py: Python<'_>, root: String, keep: u32) -> PyResult<()> {
        let path = PathBuf::from(root);
        py.detach(|| {
            self.with_arena(|arena| store::write_store(arena, &path, arena.step_count(), keep))
        })
    }

    fn load_store(&self, py: Python<'_>, root: String, step: Option<u32>) -> PyResult<(Self, u32)> {
        let path = PathBuf::from(root);
        self.donate(py, move |a| match store::read_store(a, &path, step) {
            Ok(res) => Ok(res),
            Err((prev, err)) => Err((Some(prev), err)),
        })
    }

    fn digest(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.with_arena(ArenaBox::digest))
    }

    fn layout(&self) -> PyResult<Vec<train::LayoutEntry>> {
        self.with_arena(|arena| Ok(arena.layout()))
    }

    fn plan_info(&self) -> PyResult<train::PlanTuple> {
        self.with_arena(|arena| Ok(train::plan_tuple(arena.plan_stats())))
    }

    fn group_policy(&self) -> PyResult<(String, String, String, String)> {
        self.with_arena(|arena| {
            let [trunk, expert, embed, norm] = arena.group_policy();
            Ok((
                String::from(trunk),
                String::from(expert),
                String::from(embed),
                String::from(norm),
            ))
        })
    }

    fn stage_policy(&self) -> PyResult<train::StageTuple> {
        self.with_arena(|arena| Ok(arena.stage_policy()))
    }

    fn credit_policy(&self) -> PyResult<train::CreditTuple> {
        self.with_arena(|arena| Ok(train::credit_tuple(arena.credit_policy())))
    }

    #[getter]
    fn param_count(&self) -> PyResult<usize> {
        self.with_arena(|arena| Ok(arena.param_count()))
    }

    #[getter]
    fn seq_len(&self) -> PyResult<usize> {
        self.with_arena(|arena| Ok(arena.seq_len()))
    }

    #[getter]
    fn step_count(&self) -> PyResult<u32> {
        self.with_arena(|arena| Ok(arena.step_count()))
    }

    #[getter]
    fn consumed(&self) -> PyResult<bool> {
        parse::slot_empty(&self.inner)
    }

    #[getter]
    fn device(&self) -> PyResult<&'static str> {
        self.with_arena(|arena| Ok(arena.device()))
    }
}
