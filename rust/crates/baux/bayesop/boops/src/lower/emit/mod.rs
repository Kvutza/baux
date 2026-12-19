//! Pure-functional (`#![no_std]`) FBIP SSA emission primitives shared across
//! all `bayes_op` lowering modules (`emit`).
//!
//! Sits at the base of the acyclic lowering DAG (depends only on `arena`,
//! `ir`, and `plan`, with zero imports from architecture or optimizer
//! lowerers):
//! - `SpecBag`: deduplicated `(KernelSpec, TileSchedule)` registry.
//! - `CastCache`: per-value `(ValId, DType, transposed)` low-precision cache.
//! - `LowerCtx`: linear FBIP builder threading `(PlanBuilder, SpecBag,
//!   CastCache, TileSchedule, Option<DType>)` and deriving step names directly
//!   from `KernelSpec::name` so stringly-typed name/index drift is impossible.
//! - Unified GEMM / low-precision GEMM / transpose (`mat_flip`, `mat_bflip`)
//!   helpers eliminating all `mhc_gemm` / `SpecBag { items }` shims.

mod ctx;
mod gemm;
mod sched;
mod spec;

pub use ctx::{LowerCtx, pers_many};
pub use gemm::{GemmCall, gemm_step};
pub use sched::f32_sched;
pub use sched::low_gemm;
pub use spec::{CastCache, SpecBag, kstep, make_view};
pub use spec::{mat_bflip, mat_flip};
