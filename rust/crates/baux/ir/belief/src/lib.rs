//! Belief kernel construction.
extern crate alloc;
#[cfg(test)]
use ::cpu::cpu;
#[cfg(test)]
use ::hlo::hlo;
#[cfg(test)]
use ::msl::metal;
#[cfg(test)]
use ::ops::ops;
#[cfg(test)]
use ::tileir::tileir;
use ::uop::uop;
pub mod belief;
