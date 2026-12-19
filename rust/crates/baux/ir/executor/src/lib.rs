//! Plan execution and storage.
extern crate alloc;
use ::cpu::cpu;
#[cfg(test)]
use ::ops::ops;
use ::plan::plan;
use ::uop::uop;
#[cfg(test)]
mod repeat;
#[path = "runtime/mod.rs"]
pub mod target;
