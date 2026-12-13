//! Generate, lower and compare complete programs before fixing scratch
//! placement. The same search operates on tensor expressions and native
//! training plans.

mod algebra;
#[cfg(test)]
mod audit;
mod grad;
mod graph;
mod kernel;
mod lower;
mod program;
mod schedule;
mod select;
#[cfg(test)]
mod tests;
mod verify;

pub use algebra::{Certificate, Reordered};
pub use graph::{Axis, Graph, Tensor};
pub use lower::Module;
pub use program::{Executable, Kernels, Recipe, Source};
pub use select::{Algorithm, Choice, Policy};
pub use verify::{ErrorStats, Interface, Tolerance};
