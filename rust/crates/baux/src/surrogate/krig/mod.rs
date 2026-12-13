//! Host full-space `KrigSurrogate` backed by `#![no_std]` Local Ordinary
//! Kriging (`laGP`, Gramacy & Apley 2015) with exact full-`R^D`
//! `k`-nearest-neighbor retrieval and closed-form Dubrule (1983) LOO
//! hyperparameter selection.
mod fit;
#[cfg(test)]
mod tests;
mod tune;
pub use fit::KrigSurrogate;
