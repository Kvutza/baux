//! Thin PyO3 Stratum-3 adapter exposing `baux::train` (`Arena`, `Pending`,
//! `StepGuard`, `schedule_eta`, checkpoint store ops, and `train_boep`).

use baux::semantics::bayes_op::{LrSchedule, schedule_eta as eval_schedule_eta};
use bayesop::StepGuard;
use pyo3::{exceptions::PyValueError, prelude::*};

pub mod arena;
pub mod corpus;
pub mod job;
pub mod parse;
pub mod spec;
pub mod store;
pub mod target;

pub use arena::{PyArena, PyPending};
pub use job::{checkpoint_steps, load_states, rollback, save_states, train_boep};

/// Evaluates normalized learning-rate multiplier `eta in [0, 1]` using the
/// canonical Rust `baux::semantics::bayes_op::schedule_eta` implementation.
#[pyfunction]
#[pyo3(signature = (kind, round, total, warmup_frac=0.03, decay_frac=0.20, warmup=32, t0=512.0))]
pub fn schedule_eta(
    kind: &str,
    round: u32,
    total: u32,
    warmup_frac: f32,
    decay_frac: f32,
    warmup: u32,
    t0: f32,
) -> PyResult<f32> {
    let sched = match kind {
        "cosine" => LrSchedule::Cosine,
        "wsd" => LrSchedule::Wsd {
            warmup_frac,
            decay_frac,
        },
        "wsqd" => LrSchedule::WsdSqrt {
            warmup,
            t0,
            decay_frac,
        },
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown schedule {kind:?}; expected 'wsd', 'cosine', or 'wsqd'"
            )));
        }
    };
    Ok(eval_schedule_eta(sched, round, total))
}

/// Pure immutable step-size reliability guard (`StepGuard::observe`).
#[pyclass(name = "StepGuard", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PyStepGuard {
    inner: StepGuard,
}

#[pymethods]
impl PyStepGuard {
    #[new]
    fn new() -> Self {
        Self {
            inner: StepGuard::new(),
        }
    }

    #[getter]
    fn ema_loss(&self) -> f64 {
        self.inner.ema_loss
    }

    #[getter]
    fn scale(&self) -> f32 {
        self.inner.scale
    }

    #[getter]
    fn backoffs(&self) -> u32 {
        self.inner.backoffs
    }

    fn observe(&self, loss: f64) -> (Self, f32) {
        let (next, scale) = self.inner.observe(loss);
        (Self { inner: next }, scale)
    }

    fn __repr__(&self) -> String {
        format!(
            "StepGuard(ema_loss={:.4}, scale={:.4}, backoffs={})",
            self.inner.ema_loss, self.inner.scale, self.inner.backoffs
        )
    }
}
