//! Buck host semopt modules. CUDA and extraction use the same sources via
//! lib.rs.
extern crate alloc;
extern crate self as baux;
pub use crate as semantics;
pub use optimizer::*;
pub use semcore::{abi, half, key, numerical, random, real, shape};
pub mod affine;
pub mod categorical;
pub mod morbo;
pub mod neighbor;
pub mod optimizer;
pub mod pool;
pub mod stiefel;
pub mod ybounds;
