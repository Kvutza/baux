//! Graph synthesis and verification.
extern crate alloc;
use ::executor::target;
use ::fuse::fuse;
#[cfg(test)]
use ::msl::metal;
use ::ops::ops;
use ::plan::plan;
use ::schedule::schedule;
#[cfg(test)]
use ::tileir::tileir;
use ::uop::uop::*;
pub mod synth;
