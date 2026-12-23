//! Single-source SSA IR lowering for uniform without-replacement negative
//! shortlist readouts (`ReadoutPlan`, `lower_readout`) and the composite
//! unified-IR [`ModelConfig`] `bomhc` architecture (`MhcPlan`, `lower_mhc`:
//! 4-stream modified hyper-connections with 8-step Sinkhorn-Knopp,
//! selective-FBT recurrence when `layers == 5`, YaRN RoPE, static
//! `local_window` in single-chunk mode or Visit-0 Quest `[TZZ+24]` routing in
//! streaming mode, 1 shared + `experts` routed SwiGLU MoE with capacity factor
//! `1.5` dropping overflow tokens, optional Moreau `belief::prox_step`, and
//! uniform negative shortlist or chunked exact softmax readout).
//!
//! Academic grounding:
//! - Bengio & Senécal (2008), IEEE TNN 19(4):713-722; Jean et al. (2015),
//!   sampled softmax with uniform without-replacement negative offset `logit -
//!   log_q`.
//! - Peng, Quesnelle, Fan, & Shippole (2024), "YaRN", arXiv:2309.00071.
//! - Tang et al. (2024), "Quest", ICML 2024, arXiv:2406.10774.
//! - Xie et al. (2025), "mHC", arXiv:2512.24880 (adapted with simplex `H_pre`,
//!   learnable identity blend `control[3]`, and 8 Sinkhorn iterations).
//! - Dai et al. (2024), "DeepSeekMoE", arXiv:2401.06066 (without `[WGZ+24]`
//!   auxiliary-loss-free load-balancing bias).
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
pub use crate::lower::pisa::local_window;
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
pub use step::{DEFAULT_ROLIM, MhcPlan, MhcSource, lower_mhc, mhc_source};
