//! Pure FBIP unified-IR neural training runtime (`Trainer<T>`), model/optimizer
//! configuration synthesis (`config`), persistent slot inventory (`slots`),
//! and SafeTensors codec (`codec`).

pub mod codec;
pub mod job_cfg;
pub use job_cfg as config;
pub mod session;
pub mod slots;
pub mod synthesis;

pub use job_cfg::{ArchKind, TrainJob, build_mhc, build_spec, dense_cfg, mhc_cfg, pad_vocab};
pub use session::{
    AuditTuple, CreditTuple, GroupRow, MetricsTuple, PlanKind, ProfileTuple, SpanTuple, StageTuple,
    StepMetrics, Trainer, credit_tuple, profile_tuple,
};
pub use slots::{LayoutEntry, SlotMeta};
pub use synthesis::{PlanRecipe, PlanStats, PlanTuple, SynthCtx, plan_tuple};

/// Linear-ownership target-erased interface implemented by `Trainer<T>` and
/// multi-target dispatch wrappers (`ArenaBox`) so shell checkpoint I/O and
/// corpus training loops stay target-agnostic without `&mut self`.
pub trait ExecArena: Sized {
    fn step_run(
        self,
        tokens: &[u32],
        labels: &[u32],
        lr: f32,
        elr: f32,
        eta: f32,
    ) -> Result<(Self, StepMetrics), (Option<Self>, String)>;

    fn step_lrs(
        self,
        tokens: &[u32],
        labels: &[u32],
        lrs: ::executor::target::GroupLrs,
        eta: f32,
    ) -> Result<(Self, StepMetrics), (Option<Self>, String)> {
        self.step_run(tokens, labels, lrs.trunk, lrs.embed, eta)
    }

    fn eval_nll(
        self,
        tokens: &[u32],
        labels: &[u32],
        zero: Option<&[String]>,
    ) -> Result<(Self, f64), (Option<Self>, String)>;

    fn export_bytes(&self) -> Result<Vec<u8>, String>;

    fn import_bytes(self, blob: &[u8]) -> Result<Self, (Self, String)>;

    fn inventory(&self) -> Vec<(String, Vec<usize>)>;

    fn step_count(&self) -> u32;

    fn plan_stats(&self) -> &PlanStats;
}

impl<T: ::executor::target::Target<Err = String>> ExecArena for Trainer<T> {
    fn step_run(
        self,
        tokens: &[u32],
        labels: &[u32],
        lr: f32,
        elr: f32,
        eta: f32,
    ) -> Result<(Self, StepMetrics), (Option<Self>, String)> {
        Trainer::step_run(self, tokens, labels, lr, elr, eta)
    }

    fn step_lrs(
        self,
        tokens: &[u32],
        labels: &[u32],
        lrs: ::executor::target::GroupLrs,
        eta: f32,
    ) -> Result<(Self, StepMetrics), (Option<Self>, String)> {
        Trainer::step_lrs(self, tokens, labels, lrs, eta)
    }

    fn eval_nll(
        self,
        tokens: &[u32],
        labels: &[u32],
        zero: Option<&[String]>,
    ) -> Result<(Self, f64), (Option<Self>, String)> {
        Trainer::eval_nll(self, tokens, labels, zero)
    }

    fn export_bytes(&self) -> Result<Vec<u8>, String> {
        Trainer::export_bytes(self)
    }

    fn import_bytes(self, blob: &[u8]) -> Result<Self, (Self, String)> {
        Trainer::import_bytes(self, blob)
    }

    fn inventory(&self) -> Vec<(String, Vec<usize>)> {
        Trainer::inventory(self)
    }

    fn step_count(&self) -> u32 {
        Trainer::step_count(self)
    }

    fn plan_stats(&self) -> &PlanStats {
        Trainer::plan_stats(self)
    }
}
