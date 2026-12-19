//! Compile, differentially validate and time whole executable plans.

mod compare;
mod history;
mod runner;
mod search;
mod tensors;
#[cfg(test)]
mod tests;

pub use runner::{DenseCfg, MhcJobCfg};
pub use search::{Experiment, Selection, Trial};
pub use tensors::Compiled;

use ::executor::target::{State, Target};
use ::plan::plan::CompiledPlan;
use ::synth::synth::{Choice, Kernels, Policy, Recipe};

/// A complete program with reproducible resident state. `load` must not
/// mutate the user's live state. A held-out run uses independent input data.
pub trait Workload {
    type Device: Target<Err = String>;
    type Model;

    fn baseline(&self) -> Choice {
        Choice {
            recipe: Recipe::Separate,
            ..Choice::default()
        }
    }
    fn choices(&self, policy: Policy) -> Vec<Choice>;
    fn build(&self, choice: Choice, policy: Policy) -> Result<Self::Model, String>;
    fn parts(model: &Self::Model) -> (&CompiledPlan, &Kernels);
    fn load(&self, model: &Self::Model, case: usize) -> Result<State<Self::Device>, String>;
    fn run(
        &self,
        model: &Self::Model,
        state: State<Self::Device>,
    ) -> Result<State<Self::Device>, String>;
}
