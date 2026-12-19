//! Generate, lower and compare complete programs before fixing scratch
//! placement. The same search operates on tensor expressions and native
//! training plans.

mod ad;
mod algebra;
mod emit;
mod grad;
mod graph;
mod kernel;
mod lower;
mod policy;
mod program;
mod schedule;
mod select;
#[cfg(test)]
mod tests;
mod verify;

pub use ad::{AdGraph, AdOps, AdSlot, AdVar, PullFn};
pub use algebra::{Certificate, Reordered};
pub use emit::SymSpec;
pub use graph::{Axis, Graph, Tensor};
pub use lower::Module;
pub use policy::{
    BackpropPolicy, CreditKind, CustomSpec, CustomVjp, KaczPolicy, NaturalPolicy, PullPolicy,
    fn_vjp,
};
pub use program::{Executable, Kernels, Recipe, Source};
pub use select::{Algorithm, Choice, Policy};
pub use verify::{ErrorStats, Interface, Tolerance};
