//! Single-source (`no_std`) SSA IR lowering for shortlist / Gumbel-Top-K
//! (`K = 8`) unbiased softmax readouts (`ReadoutPlan`, `lower_readout`) and
//! full declarative [`ModelConfig`] `mHC4` training (`MhcPlan`, `lower_mhc`:
//! YaRN + PISA `BlockSparseAttn` / `SparseAttnPull` + Top-K routed SwiGLU MoE
//! `RaggedGemm` + optional composite Moreau `belief::prox_step`).
//!
//! Academic grounding:
//! - Kool, van Hoof, & Welling (2019), "Stochastic Beams and Where to Find
//!   Them: The Gumbel-Top-k Trick for Sampling Sequences Without Replacement,"
//!   ICML, PMLR 97:3499-3508, arXiv:1903.06059 (Sec. 2 & Sec. 4.1 Eq. 14-15:
//!   without-replacement Gumbel-Top-K negative shortlist + self-normalized
//!   Horvitz-Thompson log-inclusion offset `logit - log_q`).
//! - Bengio & Senécal (2008), "Adaptive Importance Sampling to Accelerate
//!   Training of a Neural Probabilistic Language Model," IEEE TNN
//!   19(4):713-722.
//! - Peng, Quesnelle, Fan, & Shippole (2024), "YaRN: Efficient Context Window
//!   Extension of Large Language Models," ICLR 2024, arXiv:2309.00071.
//! - Polson, Scott, & Windle (2013), "Bayesian Inference for Logistic Models
//!   Using Pólya-Gamma Latent Variables," JASA 108(504):1339-1349.
mod bwd;
mod commit;
mod fwd;
mod head;
mod layout;
mod nat;
mod ops;
mod specs;
mod step;
#[cfg(test)]
mod tests;
pub use crate::lower::moe_ops::exp_tile;
pub use crate::lower::moe_ops::moe_bcast;
pub use crate::lower::moe_ops::moe_pack;
pub use crate::lower::moe_ops::moe_sum;
pub use crate::lower::pisa::PisaBatch;
pub use crate::lower::pisa::PisaSlots;
pub use crate::lower::pisa::kv_split;
pub use crate::lower::pisa::local_pisa;
pub use crate::lower::pisa::q_split;
pub use crate::lower::readout::MhcCfg;
pub use crate::lower::readout::ReadoutPlan;
pub use crate::lower::readout::ReadoutSlots;
pub use crate::lower::readout::ShortSlots;
pub use crate::lower::readout::ShortlistBatch;
pub use crate::lower::readout::TokCsr;
pub use crate::lower::readout::adam_tick;
pub use crate::lower::readout::gated_adam;
pub use crate::lower::readout::logit_offset;
pub use crate::lower::readout::lower_readout;
pub use crate::lower::readout::sample_shortlist;
pub use crate::lower::readout::shortlist_dims;
pub use crate::lower::readout::zero_mat;
pub use crate::lower::routed::DenseSlots;
pub use crate::lower::routed::MoeSlots;
pub use crate::lower::routed::RouteBatch;
pub use crate::lower::routed::RouteTbl;
pub use crate::lower::routed::SharedSlots;
pub use crate::lower::routed::build_route;
pub use layout::MhcSlots;
pub use ops::{LayerAcc, LayerSlots, SiteAcc, StreamMhc, VisitKv};
#[cfg(test)]
use step::lower_mhcl;
pub use step::{MhcPlan, MhcSource, lower_mhc, mhc_source};
