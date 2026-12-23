//! Buck host semcore modules. CUDA and extraction use the same sources via
//! lib.rs.
extern crate alloc;
extern crate self as baux;
pub use crate as semantics;
pub use real::Real;
pub mod abi;
pub mod half;
pub mod key;
pub mod numerical;
pub mod random;
pub mod real;
pub mod shape;
