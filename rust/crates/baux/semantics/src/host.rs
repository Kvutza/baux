//! Host facade over independent Buck targets. CUDA and extraction use lib.rs.
extern crate alloc;
extern crate self as baux;
pub use crate as semantics;
pub use semcore::*;
pub use semmisc::*;
pub use semmodel::*;
pub use semopt::*;
pub mod autotune;
pub mod bayes_op;
pub mod compute;
pub mod hnet;
pub mod kernel;
pub mod profile;
