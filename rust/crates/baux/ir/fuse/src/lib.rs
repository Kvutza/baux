//! Kernel fusion and rewriting.
extern crate alloc;
#[cfg(test)]
use ::cpu::cpu;
use ::egraph::egraph;
#[cfg(test)]
use ::executor::target;
#[cfg(test)]
use ::msl::metal;
#[cfg(test)]
use ::ops::ops;
use ::plan::plan;
#[cfg(test)]
use ::tileir::tileir;
use ::uop::uop;
pub mod fuse;
