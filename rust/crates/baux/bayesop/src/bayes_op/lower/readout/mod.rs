//! Pure-functional (`#![no_std]`) shortlist / Gumbel-Top-K (`K = 8`) unbiased
//! softmax readout lowering (`ReadoutPlan`, `lower_readout`), padded-vocab
//! exact softmax kernels, AdamW helpers, and shared [`MhcCfg`].
//!
//! Grounded in Kool, van Hoof, & Welling (2019, ICML, arXiv:1903.06059)
//! self-normalized Horvitz-Thompson Gumbel-Top-K without replacement and
//! Polson, Scott, & Windle (2013) Pólya-Gamma updates.
mod lower;
mod ops;
mod sample;
pub use lower::{
    MhcCfg, ReadoutPlan, ReadoutSlots, ShortSlots, logit_offset, lower_readout, shortlist_dims,
};
pub(super) use lower::{RMS_EPS, alloc_shortlist, write_shortlist};
pub(super) use ops::{
    ADAM_B1, ADAM_B2, ADAM_EPS, alloc_tokcsr, cut_rows, lse_maxp, lse_rowp, pad_rows, sig_expr,
    smax_del, sphere_cols, sphere_rows, write_tokcsr,
};
pub use ops::{TokCsr, adam_tick, gated_adam, zero_mat};
pub(super) use sample::SplitRng;
pub use sample::{ShortlistBatch, sample_shortlist};
