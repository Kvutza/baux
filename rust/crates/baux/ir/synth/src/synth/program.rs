//! Program alternatives preserve every externally observable prefix.
//! Graph and schedule choices are separate, as in
//! [[WCL+25]](https://arxiv.org/abs/2405.05751).

use super::super::{KernelSpec, TileSchedule, fuse};
use crate::plan::{CompiledPlan, PlanBuilder};

pub type Kernels = Vec<(KernelSpec, TileSchedule)>;

/// IR before dispatch merging, lifetime analysis and buffer allocation.
#[derive(Clone, Debug)]
pub struct Source {
    pub builder: PlanBuilder,
    pub specs: Kernels,
    pub cuts: Vec<usize>,
    pub optimizer: Option<u32>,
}

/// A portable compiler decision. Replay always runs the legality checks again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Recipe {
    Separate,
    #[default]
    Fuse,
    Sink,
}

/// Compiled variant with projected prefix lengths in the same order as the
/// input.
#[derive(Clone, Debug)]
pub struct Executable {
    pub plan: CompiledPlan,
    pub specs: Kernels,
    pub cuts: Vec<usize>,
    pub fused: usize,
    pub barriers: usize,
}

impl Source {
    /// A cut denotes the number of completed dispatches, including zero.
    /// Equal cuts are intentional when an optional training phase is empty.
    pub fn new(builder: PlanBuilder, specs: Kernels, cuts: Vec<usize>) -> Self {
        Self {
            builder,
            specs,
            cuts,
            optimizer: None,
        }
    }

    /// First value allocated by the training update. Preserve the original
    /// optimizer wave policy after rewriting earlier phases.
    pub fn updates(mut self, first: u32) -> Self {
        self.optimizer = Some(first);
        self
    }

    pub fn compile(self, recipe: Recipe) -> Result<Executable, String> {
        let Self {
            mut builder,
            mut specs,
            mut cuts,
            optimizer,
        } = self;
        let mut steps = builder.take_steps();
        if !cuts.is_sorted() || cuts.last().is_some_and(|&c| c > steps.len()) {
            return Err("invalid program boundaries".into());
        }
        let mut fused = 0;
        if recipe != Recipe::Separate {
            (steps, specs, fused, cuts) = fuse::fuse_splits(steps, builder.values(), specs, &cuts)?;
        }
        if recipe == Recipe::Sink {
            loop {
                let n = fuse::fan_fuse(&mut steps, builder.values(), &mut specs, &mut cuts, true);
                if n == 0 {
                    break;
                }
                fused += n;
            }
        }
        if let Some(first) = optimizer {
            let start = steps
                .iter()
                .position(|s| s.writes.iter().any(|w| w.0 >= first))
                .unwrap_or(steps.len())
                .max(cuts.last().copied().unwrap_or_default());
            if recipe != Recipe::Separate
                && builder.wave_order(&mut steps, start, 768 * 1024 * 1024)?
            {
                fused += fuse::batch_waves(&mut builder, &mut steps, &specs, start);
            }
            builder = builder.opt_delay(start as u32, 2000, 8 * 1024 * 1024);
        }
        let builder = builder.with_steps(steps);
        let barriers = builder.barrier_count();
        let plan = builder.compile()?;
        Ok(Executable {
            plan,
            specs,
            cuts,
            fused,
            barriers,
        })
    }
}
