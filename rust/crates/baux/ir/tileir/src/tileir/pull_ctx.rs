//! Shared context structs for `Pattern::SparseAttnPull` backward emitters.

use super::super::uop::{AttnMask, DType};
use super::wire::TypeTag;

pub(super) struct PullCtx {
    pub(super) mask: AttnMask,
    pub(super) c0_v: u64,
    pub(super) q_buf: usize,
    pub(super) k_buf: usize,
    pub(super) v_buf: usize,
    pub(super) do_buf: usize,
    pub(super) sel_buf: usize,
    pub(super) cnt_buf: usize,
    pub(super) q_dt: DType,
    pub(super) k_dt: DType,
    pub(super) v_dt: DType,
    pub(super) do_dt: DType,
    pub(super) qk_tag: TypeTag,
    pub(super) dov_tag: TypeTag,
    pub(super) h_v: u64,
    pub(super) h_safe: u64,
    pub(super) kvh_v: u64,
    pub(super) sq_v: u64,
    pub(super) sk_v: u64,
    pub(super) d_v: u64,
    pub(super) bs_v: u64,
    pub(super) selk_v: u64,
    pub(super) td_i: i32,
    pub(super) td_s: u64,
    pub(super) td_l: i64,
    pub(super) dt_l: i64,
    pub(super) lat: u32,
    pub(super) fast_tma: bool,
    pub(super) c0: u64,
    pub(super) c1: u64,
    pub(super) scale_s: u64,
    pub(super) qk_sc: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PullSplit {
    None,
    Head,
    Query,
}

impl PullSplit {
    pub(super) const fn has_q(self) -> bool {
        matches!(self, Self::Query)
    }

    pub(super) const fn has_h(self) -> bool {
        matches!(self, Self::Head | Self::Query)
    }
}

pub(super) struct PullFlags {
    pub(super) dense: bool,
    pub(super) has_lse: bool,
    pub(super) has_rev: bool,
    pub(super) split: PullSplit,
}

pub(super) struct DkvRun {
    pub(super) pid_x: u64,
    pub(super) pid_y: u64,
    pub(super) pid_z: u64,
    pub(super) kvh: u64,
    pub(super) kv0: u64,
    pub(super) kvh_sk: u64,
    pub(super) h_lo: u64,
    pub(super) h_hi: u64,
    pub(super) qi_start: u64,
    pub(super) dkh_v: Option<u64>,
    pub(super) td: u32,
    pub(super) split: PullSplit,
}
