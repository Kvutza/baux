//! Portable choices, separated from runtime benchmarking and persistence.

use super::Recipe;
use crate::FpMode;
use baux_semantics::autotune::HardwareProfile;

/// Algorithm selection precedes fusion and tile selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Algorithm {
    #[default]
    Original,
    Chain,
    Indexed,
}

/// A replayable combination of algorithm, kernel boundaries and schedule rank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    pub algorithm: Algorithm,
    pub recipe: Recipe,
    pub rank: Option<usize>,
}

/// Limits describe the target, including whether reassociation is permitted.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub hardware: HardwareProfile,
    pub arithmetic: FpMode,
    pub scratch: u64,
}

impl Policy {
    pub fn new(hardware: HardwareProfile) -> Self {
        Self {
            hardware,
            arithmetic: FpMode::Strict,
            scratch: u64::MAX,
        }
    }

    /// Visit distinct compiler decisions before exploring deeper schedule
    /// ranks. Device-independent graph changes also apply to CPU execution.
    pub fn choices(self, algorithms: &[Algorithm]) -> Vec<Choice> {
        let mut ranks = vec![None];
        if !matches!(
            self.hardware,
            HardwareProfile::CpuNeon | HardwareProfile::CpuAvx512
        ) {
            ranks.extend((0..12).map(Some));
        }
        let mut result = Vec::new();
        for rank in ranks {
            for &algorithm in algorithms {
                if algorithm == Algorithm::Chain && !self.arithmetic.is_relaxed() {
                    continue;
                }
                for recipe in [Recipe::Fuse, Recipe::Sink, Recipe::Separate] {
                    result.push(Choice {
                        algorithm,
                        recipe,
                        rank,
                    });
                }
            }
        }
        result
    }
}
