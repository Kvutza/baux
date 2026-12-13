//! String-to-enum parsers, typed `PyDict` keyword extractors, and array
//! conversion helpers for the PyO3 training boundary.

use std::path::PathBuf;
use std::sync::Mutex;

use baux::semantics::bayes_op::LrSchedule;
use baux_autotune::train::{ArchKind, PlanRecipe};
use baux_bayesop::lower::MhcCfg;
use baux_bayesop::{OptMode, PullMode, TrainCfg};
use baux_ir::DType;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[derive(Clone, Copy)]
pub(super) enum ExecDev {
    Auto,
    Metal,
    Cuda,
    Cpu,
}

pub(super) fn kw_get<'py, T>(
    kwargs: Option<&Bound<'py, PyDict>>,
    key: &str,
    default: T,
) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
    for<'a> PyErr: From<<T as FromPyObject<'a, 'py>>::Error>,
{
    match kwargs.and_then(|d| d.get_item(key).transpose()) {
        Some(Ok(v)) => v.extract().map_err(PyErr::from),
        Some(Err(e)) => Err(e),
        None => Ok(default),
    }
}

pub(super) fn kw_str(
    kwargs: Option<&Bound<'_, PyDict>>,
    key: &str,
    default: &str,
) -> PyResult<String> {
    match kwargs.and_then(|d| d.get_item(key).transpose()) {
        Some(Ok(v)) => v.extract(),
        Some(Err(e)) => Err(e),
        None => Ok(String::from(default)),
    }
}

pub(super) fn check_keys(
    kwargs: Option<&Bound<'_, PyDict>>,
    allowed: &[&str],
    caller: &str,
) -> PyResult<()> {
    let Some(dict) = kwargs else {
        return Ok(());
    };
    for key in dict.keys() {
        let name: String = key.extract()?;
        if !allowed.contains(&name.as_str()) {
            return Err(PyTypeError::new_err(format!(
                "{caller}() got an unexpected keyword argument '{name}'"
            )));
        }
    }
    Ok(())
}

pub(super) const OPT_KEYS: &[&str] = &[
    "mode",
    "pull",
    "dtype",
    "device",
    "ridge",
    "momentum",
    "decay",
    "kron_rank",
    "strip_width",
    "polar_steps",
    "tied_cap",
    "ada_ns",
    "kacz_rows",
    "kacz_iters",
    "kacz_vel",
    "metric_gs",
    "secant",
    "recipe",
    "history_path",
    "manifest_path",
];

/// Shared optimizer keyword arguments unpacked once across `Arena.dense`,
/// `Arena.mhc`, and `train_boep`.
pub(super) struct OptArgs {
    pub mode: OptMode,
    pub pull: PullMode,
    pub dtype: Option<DType>,
    pub dev: ExecDev,
    pub recipe: PlanRecipe,
    pub history: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
    pub ridge: f32,
    pub momentum: f32,
    pub decay: f32,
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
}

impl OptArgs {
    pub(super) fn parse(
        kw: Option<&Bound<'_, PyDict>>,
        def_dtype: &str,
        def_ridge: f32,
        def_decay: f32,
        def_kiters: u32,
    ) -> PyResult<Self> {
        let pull = parse_pull(&kw_str(kw, "pull", "expect")?)?;
        let def_krows = if matches!(pull, PullMode::Nat) {
            32u32
        } else {
            16u32
        };
        let history = kw_get::<Option<String>>(kw, "history_path", None)?
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let manifest = kw_get::<Option<String>>(kw, "manifest_path", None)?
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Ok(Self {
            mode: parse_mode(&kw_str(kw, "mode", "newton-polar")?)?,
            pull,
            dtype: parse_dtype(&kw_str(kw, "dtype", def_dtype)?)?,
            dev: parse_dev(&kw_str(kw, "device", "auto")?)?,
            recipe: parse_recipe(&kw_str(kw, "recipe", "fuse")?)?,
            history,
            manifest,
            ridge: kw_get(kw, "ridge", def_ridge)?,
            momentum: kw_get(kw, "momentum", 0.9f32)?,
            decay: kw_get(kw, "decay", def_decay)?,
            kron_rank: kw_get(kw, "kron_rank", 8u32)?,
            strip_width: kw_get(kw, "strip_width", 16u32)?,
            polar_steps: kw_get(kw, "polar_steps", 5u32)?,
            tied_cap: kw_get(kw, "tied_cap", 0.0f32)?,
            ada_ns: kw_get(kw, "ada_ns", false)?,
            kacz_rows: kw_get(kw, "kacz_rows", def_krows)?,
            kacz_iters: kw_get(kw, "kacz_iters", def_kiters)?,
            kacz_vel: kw_get(kw, "kacz_vel", 0.0f32)?,
            metric_gs: kw_get(kw, "metric_gs", false)?,
            secant: kw_get(kw, "secant", 0.0f32)?,
        })
    }

    pub(super) fn into_traincfg(&self, seq_len: u32) -> TrainCfg {
        let mut cfg = TrainCfg::for_seq(seq_len.max(1), self.mode);
        cfg.pull = self.pull;
        cfg.gemm_dtype = self.dtype;
        cfg.ridge = self.ridge;
        cfg.momentum = self.momentum;
        cfg.decay = self.decay;
        cfg.kron_rank = self.kron_rank.clamp(1, 32);
        cfg.strip_width = self.strip_width.clamp(4, 32);
        cfg.polar_steps = self.polar_steps.max(1);
        cfg.tied_cap = self.tied_cap.max(0.0);
        cfg.ada_ns = self.ada_ns;
        cfg.kacz_rows = self.kacz_rows.max(1);
        cfg.kacz_iters = self.kacz_iters;
        cfg.kacz_vel = self.kacz_vel;
        cfg.metric_gs = self.metric_gs;
        cfg.secant = self.secant.max(0.0);
        cfg
    }

    pub(super) fn into_mhccfg(&self) -> MhcCfg {
        let mut cfg = MhcCfg::default();
        cfg.mode = self.mode;
        cfg.gemm_dtype = self.dtype;
        cfg.pull = self.pull;
        cfg.ridge = self.ridge;
        cfg.momentum = self.momentum;
        cfg.decay = self.decay;
        cfg.kacz_rows = if self.kacz_rows > 0 {
            self.kacz_rows
        } else if matches!(self.pull, PullMode::Nat) {
            32
        } else {
            16
        };
        if self.kacz_iters > 0 {
            cfg.kacz_iters = self.kacz_iters;
        } else if matches!(self.pull, PullMode::Nat) {
            cfg.kacz_iters = 1;
        }
        cfg.polar_steps = self.polar_steps.max(1);
        cfg.kron_rank = self.kron_rank.clamp(1, 32);
        cfg.strip_width = self.strip_width.clamp(4, 32);
        cfg.tied_cap = self.tied_cap.max(0.0);
        cfg.ada_ns = self.ada_ns;
        cfg.kacz_vel = self.kacz_vel.max(0.0);
        cfg.metric_gs = self.metric_gs;
        cfg.secant = self.secant.max(0.0);
        cfg
    }
}

pub(super) fn to_u32vec(arr: &PyReadonlyArray1<'_, u32>, name: &str) -> PyResult<Vec<u32>> {
    arr.as_slice()
        .map(<[u32]>::to_vec)
        .map_err(|_| PyValueError::new_err(format!("{name} must be a contiguous 1D uint32 array")))
}

pub(super) fn consumed_err() -> PyErr {
    PyValueError::new_err("model state was already consumed by a prior transition")
}

pub(super) fn slot_empty<T>(slot: &Mutex<Option<T>>) -> PyResult<bool> {
    let guard = slot
        .lock()
        .map_err(|_| PyValueError::new_err("model state lock poisoned"))?;
    Ok(guard.is_none())
}

pub(super) fn parse_sched(kind: &str) -> PyResult<LrSchedule> {
    match kind {
        "cosine" => Ok(LrSchedule::Cosine),
        "wsd" => Ok(LrSchedule::Wsd {
            warmup_frac: 0.005,
            decay_frac: 0.20,
        }),
        "wsqd" => Ok(LrSchedule::wsqd()),
        _ => Err(PyValueError::new_err(format!(
            "unsupported schedule {kind:?}; expected 'wsd', 'cosine', or 'wsqd'"
        ))),
    }
}

pub(super) fn parse_arch(raw: &str) -> PyResult<ArchKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "dense" | "transformer" => Ok(ArchKind::Dense),
        "mhc4" | "fbt" => Ok(ArchKind::Mhc4),
        other => Err(PyValueError::new_err(format!(
            "unsupported arch {other:?}; expected 'dense' or 'mhc4'"
        ))),
    }
}

pub(super) fn parse_mode(raw: &str) -> PyResult<OptMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mnd-polar" | "mnd_polar" => Ok(OptMode::MndPolar),
        "mnd-diag" | "mnd_diag" => Ok(OptMode::MndDiag),
        "polar" => Ok(OptMode::Polar),
        "kron-polar" | "kron_polar" => Ok(OptMode::KronPolar),
        "kron-diag" | "kron_diag" => Ok(OptMode::KronDiag),
        "newton-polar" | "newton_polar" => Ok(OptMode::NewtonPolar),
        "rmt-polar" | "rmt_polar" => Ok(OptMode::RmtPolar),
        "rel-faml" | "rel_faml" => Ok(OptMode::RelFaml),
        "strip-polar" | "strip_polar" => Ok(OptMode::StripPolar),
        "poly-polar" | "poly_polar" => Ok(OptMode::PolyPolar),
        "polya" => Ok(OptMode::Polya),
        other => Err(PyValueError::new_err(format!(
            "unsupported mode {other:?}; expected 'polar', 'strip-polar', 'poly-polar', 'rmt-polar', 'rel-faml', 'newton-polar', 'kron-polar', 'mnd-polar', 'mnd-diag', 'kron-diag', or 'polya'"
        ))),
    }
}

pub(super) fn parse_dtype(raw: &str) -> PyResult<Option<DType>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(Some(DType::Bf16)),
        "f16" | "fp16" => Ok(Some(DType::F16)),
        "f32" | "fp32" => Ok(None),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype {other:?}; expected 'f32', 'bf16', or 'f16'"
        ))),
    }
}

pub(super) fn parse_pull(raw: &str) -> PyResult<PullMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "expect" => Ok(PullMode::Expect),
        "kacz" => Ok(PullMode::Kacz),
        "nat" => Ok(PullMode::Nat),
        other => Err(PyValueError::new_err(format!(
            "unsupported pull {other:?}; expected 'expect', 'kacz', or 'nat'"
        ))),
    }
}

pub(super) fn parse_dev(raw: &str) -> PyResult<ExecDev> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(ExecDev::Auto),
        "metal" => Ok(ExecDev::Metal),
        "cuda" => Ok(ExecDev::Cuda),
        "cpu" => Ok(ExecDev::Cpu),
        other => Err(PyValueError::new_err(format!(
            "unsupported device {other:?}; expected 'auto', 'metal', 'cuda', or 'cpu'"
        ))),
    }
}

pub(super) fn parse_recipe(raw: &str) -> PyResult<PlanRecipe> {
    PlanRecipe::parse(raw).map_err(PyValueError::new_err)
}
