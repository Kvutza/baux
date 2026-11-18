//! Native CUDA optimizer updates. Model backward supplies the analytic
//! gradients.
pub use baux::semantics::muon::reference;
pub use baux_cuda_device::muon::{Shape, Step};

mod aux;
mod polar;
mod verify;

pub use aux::{Adam, MeqMatrix, MeqVector};
pub use polar::{Muon, MuonVs, Workspace};
pub use verify::{measure, verify};
