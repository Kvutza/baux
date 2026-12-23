//! Pure `#![no_std]` FBIP `[Cat 5]` global Kriging coordinator (`BoepCoord`)
//! driving `[Cat 4]` BO-EP hyperparameters on held-out validation NLL.
//!
//! Operates directly in normalized `[0, 1]^5` hyperparameter space over
//! `BoepConfig` (`lr`, `lr_embed`, `ridge`, `forgetting`, `decay`) using
//! `[Cat 3]` Local Ordinary Kriging (`LocalKrig`, `KrigKernel::Matern52`,
//! closed-form Dubrule 1983 LOO via `tune_local`), `StepGuard`-style
//! non-finite penalty capping, and `Q = 64` local-trust-region + full-space
//! R-sequence/SplitMix64 LCB acquisition.
mod bounds;
mod state;
#[cfg(test)]
mod tests;
pub use bounds::{COORD_DIM, CoordBounds};
#[cfg(test)]
use state::rseq_point;
pub use state::{BoepCoord, POOL_SIZE};
