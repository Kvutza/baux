//! Semantic precision contracts for `baux::ir::uop`.

pub(super) use super::TileSchedule;

/// Precision budget issued by the semantics layer and spent by scheduling:
/// the only FP-relaxation freedoms the autotuner may exercise. `EXACT`
/// forbids relaxed accumulation and split-K reassociation (both change FP
/// rounding vs the denotation). SRAM accounting knobs such as
/// `TileSchedule::stage_dtype` are not precision freedoms and stay in the
/// schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrecisionContract {
    pub relax_fp: bool,
    pub split_k: bool,
}

impl PrecisionContract {
    pub const EXACT: Self = Self {
        relax_fp: false,
        split_k: false,
    };
}

impl Default for PrecisionContract {
    fn default() -> Self {
        Self::EXACT
    }
}
