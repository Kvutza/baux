extern crate self as baux;

pub use baux_artifact as artifact;

#[path = "src/lib.rs"]
pub mod neighbor_index;

pub use neighbor_index::*;
