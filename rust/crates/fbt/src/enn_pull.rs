//! ENN local-scale 512D hidden-state transport for BO-EP.
//!
//! Competes directly against BO-EP's global linear ridge pullback
//! `B_0 = (X_ro^T X_ro / T + ridge * I)^{-1} (X_ro^T H / T)` via peer-reviewed
//! local-scale nonparametric transport operators built on BAUX's canonical
//! `baux::semantics::neighbor::Dissimilarity` and
//! `baux::semantics::bayes_op::ChartSpec`.

#[cfg(test)]
#[path = "enn_pull/chain.rs"]
mod chain;
#[cfg(test)]
#[path = "enn_pull/gpu.rs"]
mod gpu;
#[cfg(test)]
#[path = "enn_pull/kpop.rs"]
mod kpop;
#[cfg(test)]
#[path = "enn_pull/oracle.rs"]
mod oracle;
#[cfg(test)]
#[path = "enn_pull/tests.rs"]
mod tests;
