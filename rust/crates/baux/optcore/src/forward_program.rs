//! Semantic execution IR and performance contract helpers.

mod contract;

pub use crate::baux::semantics::mhc4;
pub use crate::baux::semantics::model::{ModelProgram, ProgramKind};
pub use crate::baux::semantics::recurrence::RecurrentCore;
pub use crate::baux::semantics::schedule::{Backend, BackendSchedule, Compiler, ScheduledKernel};
pub use crate::baux::semantics::shape::{MHC4_COEFFS, MHC4_PARAMS, MHC4_PATCH, PISA_BYTES};
pub use contract::{perf_digest, perf_sources};
