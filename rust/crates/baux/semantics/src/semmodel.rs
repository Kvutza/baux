//! Buck host semmodel modules. CUDA and extraction use the same sources via
//! lib.rs.
extern crate alloc;
extern crate self as baux;
pub use crate as semantics;
pub use semcore::{abi, random, shape};
pub use semmisc::{graph, recurrence, tensor};
pub mod context;
pub mod mhc4;
pub mod model;
pub mod schedule;
