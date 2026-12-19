//! Buck host semmisc modules. CUDA and extraction use the same sources via
//! lib.rs.
extern crate alloc;
extern crate self as baux;
pub use crate as semantics;

pub mod arena;
pub mod cut;
pub mod dispatch;
pub mod float;
pub mod gaussian;
pub mod graph;
pub mod hazard;
pub mod memory;
pub mod muon;
pub mod proposal;
pub mod recurrence;
pub mod tensor;
